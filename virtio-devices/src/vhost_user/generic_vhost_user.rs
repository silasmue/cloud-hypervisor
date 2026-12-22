// Copyright 2019 Intel Corporation. All Rights Reserved.
// Copyright 2025 Demi Marie Obenour.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::os::fd::{AsRawFd, RawFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::{io, result};

use anyhow::anyhow;
use event_monitor::event;
use log::{error, info, warn};
use seccompiler::SeccompAction;
use vhost::vhost_user::message::{
    VhostUserConfigFlags, VhostUserMMap, VhostUserMMapFlags, VhostUserProtocolFeatures,
    VhostUserShMemConfig,
};
use vhost::vhost_user::{FrontendReqHandler, VhostUserFrontend, VhostUserFrontendReqHandler};
use vm_allocator::page_size::get_page_size;
use vm_migration::protocol::MemoryRangeTable;
use vm_migration::{Migratable, MigratableError, Pausable, Snapshot, Snapshottable, Transportable};
use vmm_sys_util::eventfd::EventFd;

use super::vu_common_ctrl::VhostUserHandle;
use super::{Error, Result};
use crate::device::ActivationContext;
use crate::seccomp_filters::Thread;
use crate::vhost_user::{PostcopyHandler, VhostUserCommon, VhostUserState};
use crate::{
    ActivateResult, GuestRegion, VIRTIO_F_ACCESS_PLATFORM, VirtioCommon, VirtioDevice,
    VirtioInterrupt, VirtioInterruptType, VirtioSharedMemory, VirtioSharedMemoryList,
};

pub type State = VhostUserState<()>;

/// Entries in the `memory_sizes` array of VHOST_USER_GET_SHMEM_CONFIG.
const MAX_SHMEM_REGIONS: usize = 256;

/// Shared memory capabilities that fit into the PCI capability space (up to
/// 0xc0, pci/src/configuration.rs) after the other ones of a virtio device.
const MAX_SHMEM_CAPABILITIES: usize = 1;

/// Validate a VHOST_USER_GET_SHMEM_CONFIG reply and return the region sizes
/// indexed by shmid, without trailing unused ids.
///
/// The array index is the shmid and `nregions` counts the non-zero entries
/// (vhost-user specification, "VIRTIO Shared Memory Region configuration").
/// Each size must be a multiple of the page size; a size of 0 marks an unused
/// shmid.
fn shmem_sizes_from_config(cfg: &VhostUserShMemConfig, page_size: u64) -> Result<Vec<u64>> {
    let nregions = cfg.nregions as usize;
    let sizes = cfg.memory_sizes;
    if nregions > MAX_SHMEM_REGIONS {
        return Err(Error::VhostUserInvalidShmemConfig(format!(
            "{nregions} regions, at most {MAX_SHMEM_REGIONS} are possible"
        )));
    }
    let used = sizes.iter().filter(|size| **size != 0).count();
    if used != nregions {
        return Err(Error::VhostUserInvalidShmemConfig(format!(
            "nregions is {nregions}, but {used} region sizes are non-zero"
        )));
    }
    if let Some((shmid, size)) = sizes
        .iter()
        .enumerate()
        .find(|(_, size)| **size % page_size != 0)
    {
        return Err(Error::VhostUserInvalidShmemConfig(format!(
            "region {shmid} size {size:#x} is not a multiple of the page size {page_size:#x}"
        )));
    }
    let end = sizes
        .iter()
        .rposition(|size| *size != 0)
        .map_or(0, |i| i + 1);
    Ok(sizes[..end].to_vec())
}

/// Where the VIRTIO Shared Memory Regions sit in the window that backs them.
#[derive(Clone)]
pub struct ShmemLayout {
    /// Window length in bytes, a power of two: the window is a PCI BAR.
    pub window_len: u64,
    /// Regions indexed by shmid, back to back from offset 0; a zero length
    /// marks an unused shmid.
    pub regions: Vec<VirtioSharedMemory>,
}

impl ShmemLayout {
    /// Lay out regions of `sizes`, indexed by shmid. The backend picks the
    /// sizes, so the running offset and the power of two above the total are
    /// checked: a wrapped value would give a window smaller than its regions.
    fn new(sizes: &[u64]) -> Result<Self> {
        let mut regions = Vec::with_capacity(sizes.len());
        let mut end: u64 = 0;
        for &len in sizes {
            regions.push(VirtioSharedMemory { offset: end, len });
            end = end.checked_add(len).ok_or_else(|| {
                Error::VhostUserInvalidShmemConfig(
                    "the region sizes add up to more than 2^64 bytes".to_string(),
                )
            })?;
        }
        let window_len = end.checked_next_power_of_two().ok_or_else(|| {
            Error::VhostUserInvalidShmemConfig(format!(
                "a power-of-two window for {end:#x} bytes of regions exceeds 2^64 bytes"
            ))
        })?;
        Ok(ShmemLayout {
            window_len,
            regions,
        })
    }
}

/// The layout for a VHOST_USER_GET_SHMEM_CONFIG reply, or `None` without regions.
fn shmem_layout_from_config(
    cfg: &VhostUserShMemConfig,
    page_size: u64,
) -> Result<Option<ShmemLayout>> {
    let sizes = shmem_sizes_from_config(cfg, page_size)?;
    if sizes.is_empty() {
        return Ok(None);
    }
    // Refused here, where the reason can be named: laying out the capabilities
    // would fail later without a word about the regions.
    if cfg.nregions as usize > MAX_SHMEM_CAPABILITIES {
        return Err(Error::VhostUserInvalidShmemConfig(format!(
            "{} regions, but the PCI capability space holds {MAX_SHMEM_CAPABILITIES}",
            { cfg.nregions }
        )));
    }
    ShmemLayout::new(&sizes).map(Some)
}

/// Lay an inaccessible anonymous mapping over `len` bytes at `addr`.
fn shmem_placeholder(addr: u64, len: u64) -> io::Result<()> {
    // SAFETY: callers pass a range inside the shared memory window that this
    // device owns, so MAP_FIXED replaces only mappings of that window.
    let ret = unsafe {
        libc::mmap(
            addr as *mut libc::c_void,
            len as usize,
            libc::PROT_NONE,
            libc::MAP_ANONYMOUS | libc::MAP_PRIVATE | libc::MAP_NORESERVE | libc::MAP_FIXED,
            -1,
            0,
        )
    };
    if ret == libc::MAP_FAILED {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// The VIRTIO Shared Memory Regions of the device and the mappings the backend
/// placed in them with VHOST_USER_BACKEND_SHMEM_MAP.
struct ShmemState {
    /// Host address of the window that holds all regions.
    host_addr: u64,
    /// Window length in bytes.
    window_len: u64,
    /// Regions indexed by shmid; a zero length marks an unused shmid.
    regions: Vec<VirtioSharedMemory>,
    /// Live mappings: (shmid, shm_offset) -> len.
    mappings: BTreeMap<(u8, u64), u64>,
    page_size: u64,
}

impl ShmemState {
    fn new(host_addr: u64, window_len: u64, regions: Vec<VirtioSharedMemory>) -> Self {
        ShmemState {
            host_addr,
            window_len,
            regions,
            mappings: BTreeMap::new(),
            page_size: get_page_size(),
        }
    }

    /// Host address of the range `req` names. The range must lie inside the
    /// region `req.shmid` on page boundaries; offsets are relative to the
    /// start of that region.
    fn host_range(&self, req: &VhostUserMMap) -> io::Result<u64> {
        let (shmid, offset, len) = (req.shmid, req.shm_offset, req.len);
        let Some(region) = self
            .regions
            .get(shmid as usize)
            .filter(|region| region.len != 0)
        else {
            error!("shared memory request for shmid {shmid}, which is not a region of the device");
            return Err(io::Error::from_raw_os_error(libc::EINVAL));
        };
        if len == 0 || offset % self.page_size != 0 || len % self.page_size != 0 {
            error!(
                "shared memory request {offset:#x}+{len:#x} in shmid {shmid} is not page aligned"
            );
            return Err(io::Error::from_raw_os_error(libc::EINVAL));
        }
        if offset.checked_add(len).is_none_or(|end| end > region.len) {
            let region_len = region.len;
            error!(
                "shared memory request {offset:#x}+{len:#x} exceeds shmid {shmid} of {region_len:#x} bytes"
            );
            return Err(io::Error::from_raw_os_error(libc::EINVAL));
        }
        // The region list comes from the VMM, not from this request; a region
        // reaching past the window must still never yield an address outside it.
        let Some(window_offset) = self.window_offset(region, offset, len) else {
            let window_len = self.window_len;
            error!(
                "shared memory request {offset:#x}+{len:#x} in shmid {shmid} lies outside the window of {window_len:#x} bytes"
            );
            return Err(io::Error::from_raw_os_error(libc::EINVAL));
        };
        Ok(self.host_addr + window_offset)
    }

    /// Window offset of `offset..offset + len` in `region`, if the range lies
    /// inside the window.
    fn window_offset(&self, region: &VirtioSharedMemory, offset: u64, len: u64) -> Option<u64> {
        let start = region.offset.checked_add(offset)?;
        (start.checked_add(len)? <= self.window_len).then_some(start)
    }

    /// VHOST_USER_BACKEND_SHMEM_MAP: map `fd` into a free range of a region.
    fn map(&mut self, req: &VhostUserMMap, fd: RawFd) -> io::Result<()> {
        let addr = self.host_range(req)?;
        let (shmid, offset, len, fd_offset) = (req.shmid, req.shm_offset, req.len, req.fd_offset);
        if fd_offset % self.page_size != 0 {
            error!("shared memory map with fd offset {fd_offset:#x} is not page aligned");
            return Err(io::Error::from_raw_os_error(libc::EINVAL));
        }
        // Mapping over an existing mapping is not allowed. Mappings do not
        // overlap, so only the last one starting before `offset + len` can.
        if let Some((&(_, prev_offset), &prev_len)) = self
            .mappings
            .range((shmid, 0)..(shmid, offset + len))
            .next_back()
            && prev_offset + prev_len > offset
        {
            error!(
                "shared memory map {offset:#x}+{len:#x} in shmid {shmid} overlaps \
                 {prev_offset:#x}+{prev_len:#x}"
            );
            return Err(io::Error::from_raw_os_error(libc::EBUSY));
        }
        let prot = if req.flags & VhostUserMMapFlags::WRITABLE.bits() != 0 {
            libc::PROT_READ | libc::PROT_WRITE
        } else {
            libc::PROT_READ
        };
        // SAFETY: host_range() checked that the range lies inside the window
        // this device owns, and the overlap check that it holds no mapping.
        let ret = unsafe {
            libc::mmap(
                addr as *mut libc::c_void,
                len as usize,
                prot,
                libc::MAP_SHARED | libc::MAP_FIXED,
                fd,
                fd_offset as libc::off_t,
            )
        };
        if ret == libc::MAP_FAILED {
            let e = io::Error::last_os_error();
            error!("shared memory map {offset:#x}+{len:#x} in shmid {shmid} failed: {e}");
            // A failed MAP_FIXED may have removed the placeholder.
            let _ = shmem_placeholder(addr, len);
            return Err(e);
        }
        self.mappings.insert((shmid, offset), len);
        Ok(())
    }

    /// VHOST_USER_BACKEND_SHMEM_UNMAP: the range must be exactly one mapping.
    fn unmap(&mut self, req: &VhostUserMMap) -> io::Result<()> {
        let addr = self.host_range(req)?;
        let (shmid, offset, len) = (req.shmid, req.shm_offset, req.len);
        if self.mappings.get(&(shmid, offset)) != Some(&len) {
            error!("shared memory unmap {offset:#x}+{len:#x} in shmid {shmid} is not a mapping");
            return Err(io::Error::from_raw_os_error(libc::EINVAL));
        }
        shmem_placeholder(addr, len).inspect_err(|e| {
            error!("shared memory unmap {offset:#x}+{len:#x} in shmid {shmid} failed: {e}");
        })?;
        self.mappings.remove(&(shmid, offset));
        Ok(())
    }

    /// Drop every mapping; the front-end does this across a device reset.
    fn unmap_all(&mut self) {
        if self.mappings.is_empty() {
            return;
        }
        match shmem_placeholder(self.host_addr, self.window_len) {
            Ok(()) => self.mappings.clear(),
            Err(e) => error!("dropping the shared memory mappings failed: {e}"),
        }
    }
}

struct BackendReqHandler {
    interrupt_cb: Arc<dyn VirtioInterrupt>,
    shmem: Option<Arc<Mutex<ShmemState>>>,
    /// VHOST_USER_PROTOCOL_F_BACKEND_SEND_FD was negotiated. Without it the
    /// backend may not pass file descriptors on the backend channel.
    backend_send_fd: bool,
}

impl BackendReqHandler {
    fn shmem(&self) -> io::Result<&Mutex<ShmemState>> {
        self.shmem.as_deref().ok_or_else(|| {
            error!("shared memory request, but the device has no shared memory regions");
            io::Error::from_raw_os_error(libc::EINVAL)
        })
    }
}

impl VhostUserFrontendReqHandler for BackendReqHandler {
    fn handle_config_change(&self) -> io::Result<u64> {
        self.interrupt_cb
            .trigger(VirtioInterruptType::Config)
            .map_err(|e| {
                error!("Failed to signal config change: {e:?}");
                io::Error::other(e)
            })?;
        Ok(0)
    }

    fn shmem_map(&self, req: &VhostUserMMap, fd: &dyn AsRawFd) -> io::Result<u64> {
        if !self.backend_send_fd {
            error!(
                "shared memory map with a file descriptor, but BACKEND_SEND_FD is not negotiated"
            );
            return Err(io::Error::from_raw_os_error(libc::EINVAL));
        }
        self.shmem()?.lock().unwrap().map(req, fd.as_raw_fd())?;
        Ok(0)
    }

    fn shmem_unmap(&self, req: &VhostUserMMap) -> io::Result<u64> {
        self.shmem()?.lock().unwrap().unmap(req)?;
        Ok(0)
    }
}

pub struct GenericVhostUser {
    vu_common: VhostUserCommon,
    id: String,
    // Hold ownership of the memory that is allocated for the device
    // which will be automatically dropped when the device is dropped
    cache: Option<VirtioSharedMemoryList>,
    shmem: Option<Arc<Mutex<ShmemState>>>,
    shmem_layout: Option<ShmemLayout>,
    seccomp_action: SeccompAction,
    exit_evt: EventFd,
    cfg_warning: AtomicBool,
}

impl GenericVhostUser {
    /// Create a new generic vhost-user device.
    #[expect(clippy::too_many_arguments)]
    pub fn new(
        id: String,
        path: &str,
        request_queue_sizes: Vec<u16>,
        device_type: u32,
        cache: Option<VirtioSharedMemoryList>,
        seccomp_action: SeccompAction,
        exit_evt: EventFd,
        access_platform_enabled: bool,
        state: Option<State>,
        postcopy_handler: Option<Arc<dyn PostcopyHandler>>,
    ) -> Result<GenericVhostUser> {
        // Calculate the actual number of queues needed.
        let num_queues =
            u16::try_from(request_queue_sizes.len()).map_err(|_| Error::BadQueueNum)?;

        // Connect to the vhost-user socket.
        let mut vu =
            VhostUserHandle::connect_vhost_user(false, path, num_queues, false, &exit_evt, |_| {
                Ok(())
            })?;

        let (
            avail_features,
            acked_features,
            acked_protocol_features,
            vu_num_queues,
            paused,
            vring_bases,
            shmem_layout,
        ) = if let Some(state) = state {
            info!("Restoring generic vhost-user {id}");
            vu.set_protocol_features_vhost_user(
                state.acked_protocol_features,
                postcopy_handler.is_some(),
            )?;

            vu.restore_state(&state)?;

            (
                state.avail_features,
                state.acked_features,
                state.acked_protocol_features,
                state.vu_num_queues,
                true,
                state.vring_bases,
                None,
            )
        } else {
            let avail_protocol_features = VhostUserProtocolFeatures::CONFIG
                | VhostUserProtocolFeatures::MQ
                | VhostUserProtocolFeatures::CONFIGURE_MEM_SLOTS
                | VhostUserProtocolFeatures::REPLY_ACK
                | VhostUserProtocolFeatures::INFLIGHT_SHMFD
                | VhostUserProtocolFeatures::LOG_SHMFD
                | VhostUserProtocolFeatures::DEVICE_STATE
                | VhostUserProtocolFeatures::BACKEND_REQ
                | VhostUserProtocolFeatures::BACKEND_SEND_FD
                | VhostUserProtocolFeatures::SHMEM;

            let avail_features = super::DEFAULT_VIRTIO_FEATURES;

            let (acked_features, acked_protocol_features) = vu.negotiate_features_vhost_user(
                avail_features,
                avail_protocol_features,
                postcopy_handler.is_some(),
            )?;

            let backend_num_queues =
                if acked_protocol_features & VhostUserProtocolFeatures::MQ.bits() != 0 {
                    vu.socket_handle()
                        .get_queue_num()
                        .map_err(Error::VhostUserGetQueueMaxNum)?
                } else {
                    num_queues as u64
                };

            if num_queues as u64 > backend_num_queues {
                error!(
                    "generic vhost-user requested too many queues ({num_queues}) \
since the backend only supports {backend_num_queues}\n",
                );
                return Err(Error::BadQueueNum);
            }

            // The region layout must be known before the PCI BAR is laid out.
            let shmem_layout =
                if acked_protocol_features & VhostUserProtocolFeatures::SHMEM.bits() != 0 {
                    let cfg = vu
                        .socket_handle()
                        .get_shmem_config()
                        .map_err(Error::VhostUserGetShmemConfig)?;
                    shmem_layout_from_config(&cfg, get_page_size())?
                } else {
                    None
                };

            let mut avail_features = acked_features;
            if access_platform_enabled {
                avail_features |= 1u64 << VIRTIO_F_ACCESS_PLATFORM;
            }

            (
                avail_features,
                0,
                acked_protocol_features,
                num_queues,
                false,
                None,
                shmem_layout,
            )
        };

        if let Some(postcopy_handler) = postcopy_handler {
            vu.start_postcopy(id.clone(), postcopy_handler)?;
        }

        let virtio_common = VirtioCommon {
            device_type,
            avail_features,
            acked_features,
            queue_sizes: request_queue_sizes,
            min_queues: 1,
            ..VirtioCommon::new(paused).map_err(Error::CreateEventFd)?
        };

        let shmem = cache.as_ref().map(Self::shmem_state);

        Ok(GenericVhostUser {
            vu_common: VhostUserCommon {
                vu: Some(Arc::new(Mutex::new(vu))),
                acked_protocol_features,
                socket_path: path.to_string(),
                vu_num_queues,
                vring_bases,
                ..VhostUserCommon::new(virtio_common)
            },
            id,
            cache,
            shmem,
            shmem_layout,
            seccomp_action,
            exit_evt,
            cfg_warning: AtomicBool::new(false),
        })
    }

    /// Layout of the regions from VHOST_USER_GET_SHMEM_CONFIG; None when the
    /// backend has no regions. The VMM allocates a window of `window_len`
    /// bytes and calls [`Self::set_cache`] with `regions` before activation.
    pub fn shmem_layout(&self) -> Option<&ShmemLayout> {
        self.shmem_layout.as_ref()
    }

    /// Hand the device the window the VMM allocated for its regions.
    /// `region_list` is indexed by shmid.
    pub fn set_cache(&mut self, cache: VirtioSharedMemoryList) {
        self.shmem = Some(Self::shmem_state(&cache));
        self.cache = Some(cache);
    }

    fn shmem_state(cache: &VirtioSharedMemoryList) -> Arc<Mutex<ShmemState>> {
        // Moving the BAR changes the guest address of the window, never its
        // host address.
        let mapping = cache.mapping.lock().unwrap();
        Arc::new(Mutex::new(ShmemState::new(
            mapping.as_ptr() as u64,
            mapping.size() as u64,
            cache.region_list.clone(),
        )))
    }

    fn state(&self) -> result::Result<State, MigratableError> {
        self.vu_common.state(())
    }

    #[cold]
    #[inline(never)]
    fn warn_no_config_access(&self) {
        if self
            .cfg_warning
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            warn!(
                "Attempt to read config space, but backend does not support config \
space access. Reads will return 0xFF and writes will be ignored."
            );
        }
    }
}

impl Drop for GenericVhostUser {
    fn drop(&mut self) {
        self.vu_common.shutdown();
    }
}

impl VirtioDevice for GenericVhostUser {
    fn device_type(&self) -> u32 {
        self.vu_common.virtio_common.device_type
    }

    fn queue_max_sizes(&self) -> &[u16] {
        &self.vu_common.virtio_common.queue_sizes
    }

    fn features(&self) -> u64 {
        self.vu_common.virtio_common.avail_features
    }

    fn ack_features(&mut self, value: u64) {
        self.vu_common.virtio_common.ack_features(value);
    }

    fn read_config(&self, offset: u64, data: &mut [u8]) {
        if (VhostUserProtocolFeatures::CONFIG.bits() & self.vu_common.acked_protocol_features) == 0
        {
            self.warn_no_config_access();

            data.fill(0xFF);
            return;
        }
        let Some(vu) = &self.vu_common.vu else {
            error!(
                "Missing vhost-user handle for socket {}",
                self.vu_common.socket_path
            );
            data.fill(0xFF);
            return;
        };
        if let Err(e) = vu
            .lock()
            .unwrap()
            .socket_handle()
            .get_config(
                offset.try_into().unwrap(),
                data.len().try_into().unwrap(),
                VhostUserConfigFlags::empty(),
                data,
            )
            .map(|(_, config)| data.copy_from_slice(&config))
        {
            error!("Failed getting generic vhost-user configuration: {e}");
            data.fill(0xFF);
        }
    }

    fn write_config(&mut self, offset: u64, data: &[u8]) {
        if (VhostUserProtocolFeatures::CONFIG.bits() & self.vu_common.acked_protocol_features) == 0
        {
            self.warn_no_config_access();
            return;
        }
        let Some(vu) = &self.vu_common.vu else {
            error!(
                "Missing vhost-user handle for socket {}",
                self.vu_common.socket_path
            );
            return;
        };
        if let Err(e) = vu.lock().unwrap().socket_handle().set_config(
            offset.try_into().unwrap(),
            VhostUserConfigFlags::WRITABLE,
            data,
        ) {
            error!("Failed setting generic vhost-user configuration: {e}");
        }
    }

    fn activate(&mut self, context: ActivationContext) -> ActivateResult {
        let ActivationContext {
            mem,
            interrupt_cb,
            queues,
            device_status,
        } = context;
        self.vu_common
            .virtio_common
            .activate(&queues, Arc::clone(&interrupt_cb))?;

        let has_backend_req = self.vu_common.acked_protocol_features
            & VhostUserProtocolFeatures::BACKEND_REQ.bits()
            != 0;

        let backend_req_handler = has_backend_req
            .then(|| {
                let mut handler = FrontendReqHandler::new(Arc::new(BackendReqHandler {
                    interrupt_cb: Arc::clone(&interrupt_cb),
                    shmem: self.shmem.clone(),
                    backend_send_fd: self.vu_common.acked_protocol_features
                        & VhostUserProtocolFeatures::BACKEND_SEND_FD.bits()
                        != 0,
                }))
                .map_err(|e| {
                    crate::ActivateError::VhostUserSetup(Error::FrontendReqHandlerCreation(e))
                })?;

                if self.vu_common.acked_protocol_features
                    & VhostUserProtocolFeatures::REPLY_ACK.bits()
                    != 0
                {
                    handler.set_reply_ack_flag(true);
                }

                Ok(handler)
            })
            // Return inner Err early, keep Option of `Ok` value
            .transpose()?;

        // Run a dedicated thread for handling potential reconnections with
        // the backend.
        let (kill_evt, pause_evt) = self.vu_common.virtio_common.dup_eventfds()?;

        let mut handler = self.vu_common.activate(
            mem,
            &queues,
            Arc::clone(&interrupt_cb),
            self.vu_common.virtio_common.acked_features,
            backend_req_handler,
            kill_evt,
            pause_evt,
        )?;

        self.vu_common.spawn_worker(
            &self.id,
            &self.seccomp_action,
            Thread::VirtioGenericVhostUser,
            &self.exit_evt,
            Arc::clone(&device_status),
            Arc::clone(&interrupt_cb),
            move |pause_common| handler.run(pause_common),
        )?;

        event!("virtio-device", "activated", "id", &self.id);
        Ok(())
    }

    fn reset(&mut self) {
        self.vu_common.reset(&self.id);
        // The backend request worker has been joined; no mapping can race this.
        if let Some(shmem) = &self.shmem {
            shmem.lock().unwrap().unmap_all();
        }
    }

    fn shutdown(&mut self) {
        self.vu_common.shutdown();
    }

    fn get_shm_regions(&self) -> Option<VirtioSharedMemoryList> {
        self.cache.clone()
    }

    fn set_shm_regions(
        &mut self,
        shm_regions: VirtioSharedMemoryList,
    ) -> result::Result<(), crate::Error> {
        if let Some(cache) = self.cache.as_mut() {
            *cache = shm_regions;
            Ok(())
        } else {
            Err(crate::Error::SetShmRegionsNotSupported)
        }
    }

    fn add_memory_region(&mut self, region: &Arc<GuestRegion>) -> result::Result<(), crate::Error> {
        self.vu_common.add_memory_region(region)
    }
}

impl Pausable for GenericVhostUser {
    fn pause(&mut self) -> result::Result<(), MigratableError> {
        self.vu_common.pause()?;
        self.vu_common.virtio_common.pause()
    }

    fn resume(&mut self) -> result::Result<(), MigratableError> {
        self.vu_common.virtio_common.resume()?;
        self.vu_common.resume()
    }
}

impl Snapshottable for GenericVhostUser {
    fn id(&self) -> String {
        self.id.clone()
    }

    fn snapshot(&mut self) -> result::Result<Snapshot, MigratableError> {
        // The mappings live in the backend and are not part of its state.
        if self.cache.is_some() {
            return Err(MigratableError::Snapshot(anyhow!(
                "generic vhost-user {}: shared memory regions cannot be snapshotted",
                self.id
            )));
        }
        self.vu_common.snapshot(&self.state()?)
    }
}
impl Transportable for GenericVhostUser {}

impl Migratable for GenericVhostUser {
    fn start_dirty_log(&mut self) -> result::Result<(), MigratableError> {
        self.vu_common.start_dirty_log()
    }

    fn stop_dirty_log(&mut self) -> result::Result<(), MigratableError> {
        self.vu_common.stop_dirty_log()
    }

    fn dirty_log(&mut self) -> result::Result<MemoryRangeTable, MigratableError> {
        self.vu_common.dirty_log()
    }

    fn notify_started_migration(&mut self) -> result::Result<(), MigratableError> {
        // Refuse here, not only in snapshot(): by then the VM is paused and
        // other vhost-user devices may have been shut down already.
        if self.cache.is_some() {
            return Err(MigratableError::MigrateSend(anyhow!(
                "generic vhost-user {}: shared memory regions cannot be migrated",
                self.id
            )));
        }
        self.vu_common.notify_started_migration()
    }

    fn notify_failed_migration(&mut self) -> result::Result<(), MigratableError> {
        self.vu_common.notify_failed_migration()
    }

    fn notify_completed_migration(&mut self) -> result::Result<(), MigratableError> {
        self.vu_common.notify_completed_migration()
    }
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::os::fd::FromRawFd;
    use std::os::unix::fs::FileExt;
    use std::os::unix::net::UnixStream;
    use std::{ptr, thread};

    use vhost::vhost_user::Backend;
    use vmm_sys_util::eventfd::EventFd;

    use super::*;

    fn einval(r: io::Result<()>) -> bool {
        r.is_err_and(|e| e.raw_os_error() == Some(libc::EINVAL))
    }

    #[test]
    fn shmem_config_is_indexed_by_shmid() {
        let p = get_page_size();
        let cfg = |n, sizes: &[u64]| VhostUserShMemConfig::new(n, sizes);
        assert_eq!(
            shmem_sizes_from_config(&cfg(1, &[0, 4 * p]), p).unwrap(),
            [0, 4 * p]
        );
        assert_eq!(
            shmem_sizes_from_config(&cfg(2, &[p, 0, 2 * p, 0]), p).unwrap(),
            [p, 0, 2 * p]
        );
        assert!(shmem_sizes_from_config(&cfg(0, &[]), p).unwrap().is_empty());
    }

    #[test]
    fn shmem_config_is_validated() {
        let p = get_page_size();
        let cfg = |n, sizes: &[u64]| VhostUserShMemConfig::new(n, sizes);
        // nregions counts the non-zero sizes; it is not a prefix length.
        shmem_sizes_from_config(&cfg(2, &[0, 4 * p]), p).unwrap_err();
        shmem_sizes_from_config(&cfg(1, &[p, p]), p).unwrap_err();
        shmem_sizes_from_config(&cfg(1, &[p + 1]), p).unwrap_err();
        shmem_sizes_from_config(&cfg(257, &[]), p).unwrap_err();
    }

    #[test]
    fn shmem_config_with_more_regions_than_capabilities_is_refused() {
        let mut cfg = VhostUserShMemConfig::default();
        assert!(shmem_layout_from_config(&cfg, 4096).unwrap().is_none());
        cfg.nregions = 1;
        cfg.memory_sizes[5] = 0x3000;
        let layout = shmem_layout_from_config(&cfg, 4096).unwrap().unwrap();
        assert_eq!((layout.window_len, layout.regions.len()), (0x4000, 6));
        cfg.nregions = 2;
        cfg.memory_sizes[0] = 0x1000;
        let Err(e) = shmem_layout_from_config(&cfg, 4096) else {
            panic!("two regions were accepted");
        };
        assert!(e.to_string().contains("2 regions"), "{e}");
    }

    #[test]
    fn shmem_layout_places_the_regions_back_to_back() {
        let p = get_page_size();
        let layout = ShmemLayout::new(&[0, 4 * p, p]).unwrap();
        let regions: Vec<_> = layout.regions.iter().map(|r| (r.offset, r.len)).collect();
        assert_eq!(regions, [(0, 0), (0, 4 * p), (4 * p, p)]);
        assert_eq!(layout.window_len, 8 * p);
    }

    #[test]
    fn shmem_layout_refuses_sizes_whose_window_overflows() {
        let p = get_page_size();
        let half = 1u64 << 63;
        assert!(
            ShmemLayout::new(&[half, half, p]).is_err(),
            "unchecked, the total wrapped to one page and so did the window"
        );
        assert!(
            ShmemLayout::new(&[half, p]).is_err(),
            "the total fits, but no power of two at or above it does"
        );
        assert_eq!(ShmemLayout::new(&[half]).unwrap().window_len, half);
    }

    /// Eight pages; shmid 0 unused, shmid 1 is four pages at window offset
    /// one page, so region and window offsets differ.
    struct Window {
        addr: u64,
        len: u64,
    }

    impl Window {
        fn new() -> (Self, ShmemState) {
            let p = get_page_size();
            let len = 8 * p;
            // SAFETY: a fresh anonymous mapping, owned by the Window.
            let addr = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    len as usize,
                    libc::PROT_NONE,
                    libc::MAP_ANONYMOUS | libc::MAP_PRIVATE | libc::MAP_NORESERVE,
                    -1,
                    0,
                )
            };
            assert_ne!(addr, libc::MAP_FAILED);
            let addr = addr as u64;
            let regions = vec![
                VirtioSharedMemory { offset: 0, len: 0 },
                VirtioSharedMemory {
                    offset: p,
                    len: 4 * p,
                },
            ];
            (Window { addr, len }, ShmemState::new(addr, len, regions))
        }
    }

    impl Drop for Window {
        fn drop(&mut self) {
            // SAFETY: unmaps the mapping created in Window::new.
            unsafe { libc::munmap(self.addr as *mut libc::c_void, self.len as usize) };
        }
    }

    fn memfd(len: u64) -> File {
        // SAFETY: plain syscall; the fd is owned by the File.
        let fd = unsafe { libc::memfd_create(c"shmem-test".as_ptr(), 0) };
        assert!(fd >= 0);
        // SAFETY: fd is a fresh descriptor nobody else owns.
        let file = unsafe { File::from_raw_fd(fd) };
        file.set_len(len).unwrap();
        file
    }

    /// Whether the byte at `addr` can be read, asked of the kernel.
    fn readable(addr: u64) -> bool {
        let sink = memfd(0);
        // SAFETY: write() reads one byte at `addr` and returns EFAULT if the
        // process cannot.
        let ret = unsafe { libc::write(sink.as_raw_fd(), addr as *const libc::c_void, 1) };
        ret == 1
    }

    fn req(shmid: u8, shm_offset: u64, len: u64) -> VhostUserMMap {
        VhostUserMMap {
            shmid,
            shm_offset,
            len,
            flags: VhostUserMMapFlags::WRITABLE.bits(),
            ..Default::default()
        }
    }

    #[test]
    fn map_offsets_are_relative_to_the_region() {
        let p = get_page_size();
        let (w, mut state) = Window::new();
        let file = memfd(p);
        file.write_all_at(b"shmid1", 0).unwrap();
        state.map(&req(1, p, p), file.as_raw_fd()).unwrap();
        // Region 1 starts one page into the window; offset p is page 2.
        let at = (w.addr + 2 * p) as *const [u8; 6];
        // SAFETY: the page was just mapped readable.
        assert_eq!(unsafe { ptr::read_volatile(at) }, *b"shmid1");
    }

    #[test]
    fn map_refuses_what_the_specification_does_not_allow() {
        let p = get_page_size();
        let (_w, mut state) = Window::new();
        let fd = memfd(4 * p);
        let fd = fd.as_raw_fd();
        assert!(einval(state.map(&req(0, 0, p), fd)), "unused shmid");
        assert!(einval(state.map(&req(2, 0, p), fd)), "unknown shmid");
        assert!(
            einval(state.map(&req(1, 3 * p, 2 * p), fd)),
            "past the region"
        );
        assert!(einval(state.map(&req(1, 1, p), fd)), "unaligned offset");
        assert!(einval(state.map(&req(1, 0, p + 1), fd)), "unaligned length");
        let mut unaligned_fd_offset = req(1, 0, p);
        unaligned_fd_offset.fd_offset = 1;
        assert!(einval(state.map(&unaligned_fd_offset, fd)));

        state.map(&req(1, 0, 2 * p), fd).unwrap();
        let overlap = state.map(&req(1, p, 2 * p), fd);
        assert_eq!(overlap.unwrap_err().raw_os_error(), Some(libc::EBUSY));
        state.map(&req(1, 2 * p, p), fd).unwrap();
        assert_eq!(state.mappings.len(), 2);
    }

    #[test]
    fn map_refuses_a_range_outside_the_window() {
        let p = get_page_size();
        // The window is the first half of the test mapping, so a range the
        // check let through would still land in memory the test owns.
        let (w, _) = Window::new();
        let fd = memfd(4 * p);
        let fd = fd.as_raw_fd();
        let past_the_window = VirtioSharedMemory {
            offset: 2 * p,
            len: 4 * p,
        };
        let mut state = ShmemState::new(w.addr, 4 * p, vec![past_the_window]);
        state.map(&req(0, 0, 2 * p), fd).unwrap();
        assert!(einval(state.map(&req(0, 2 * p, p), fd)), "past the window");

        let wrapping = VirtioSharedMemory {
            offset: 0u64.wrapping_sub(p),
            len: 4 * p,
        };
        let mut state = ShmemState::new(w.addr, 4 * p, vec![wrapping]);
        assert!(einval(state.map(&req(0, 0, p), fd)), "wrapping offset");
    }

    #[test]
    fn unmap_needs_exactly_one_mapping() {
        let p = get_page_size();
        let (w, mut state) = Window::new();
        let fd = memfd(4 * p);
        state.map(&req(1, 0, 2 * p), fd.as_raw_fd()).unwrap();
        assert!(readable(w.addr + p) && readable(w.addr + 2 * p));
        assert!(einval(state.unmap(&req(1, 0, p))), "part of a mapping");
        assert!(einval(state.unmap(&req(1, 2 * p, p))), "no mapping");
        assert!(readable(w.addr + p) && readable(w.addr + 2 * p));
        state.unmap(&req(1, 0, 2 * p)).unwrap();
        assert!(!readable(w.addr + p) && !readable(w.addr + 2 * p));
        assert!(einval(state.unmap(&req(1, 0, 2 * p))), "already unmapped");
        state.map(&req(1, 0, p), fd.as_raw_fd()).unwrap();
    }

    #[test]
    fn reset_drops_every_mapping() {
        let p = get_page_size();
        let (w, mut state) = Window::new();
        let fd = memfd(4 * p);
        state.map(&req(1, 0, p), fd.as_raw_fd()).unwrap();
        state.map(&req(1, 2 * p, p), fd.as_raw_fd()).unwrap();
        assert!(readable(w.addr + p) && readable(w.addr + 3 * p));
        state.unmap_all();
        assert!(state.mappings.is_empty());
        assert!(!readable(w.addr + p) && !readable(w.addr + 3 * p));
        state.map(&req(1, 0, 4 * p), fd.as_raw_fd()).unwrap();
    }

    struct NoInterrupt;

    impl VirtioInterrupt for NoInterrupt {
        fn trigger(&self, _int_type: VirtioInterruptType) -> io::Result<()> {
            Ok(())
        }

        fn set_notifier(
            &self,
            _int_type: u32,
            _notifier: Option<EventFd>,
            _vm: &dyn hypervisor::Vm,
        ) -> io::Result<()> {
            unimplemented!()
        }
    }

    /// A backend and this handler over a backend channel with REPLY_ACK.
    fn channel(
        state: ShmemState,
        backend_send_fd: bool,
    ) -> (FrontendReqHandler<BackendReqHandler>, Backend) {
        let mut frontend = FrontendReqHandler::new(Arc::new(BackendReqHandler {
            interrupt_cb: Arc::new(NoInterrupt),
            shmem: Some(Arc::new(Mutex::new(state))),
            backend_send_fd,
        }))
        .unwrap();
        frontend.set_reply_ack_flag(true);
        // SAFETY: dup returns a new descriptor owned by the stream.
        let sock = unsafe { UnixStream::from_raw_fd(libc::dup(frontend.get_tx_raw_fd())) };
        let backend = Backend::from_stream(sock);
        backend.set_reply_ack_flag(true);
        backend.set_shmem_flag(true);
        (frontend, backend)
    }

    #[test]
    fn backend_requests_get_a_zero_or_non_zero_reply() {
        let p = get_page_size();
        let (_w, state) = Window::new();
        let (mut frontend, backend) = channel(state, true);
        let file = memfd(p);
        let replies = thread::spawn(move || {
            [
                backend.shmem_map(&req(1, 0, p), &file).is_ok(),
                backend.shmem_map(&req(1, 0, p), &file).is_ok(),
                backend.shmem_unmap(&req(1, 0, 2 * p)).is_ok(),
                backend.shmem_unmap(&req(1, 0, p)).is_ok(),
            ]
        });
        let handled: Vec<bool> = (0..4).map(|_| frontend.handle_request().is_ok()).collect();
        let replies = replies.join().unwrap();
        assert_eq!(replies, [true, false, false, true]);
        assert_eq!(handled, replies);
    }

    #[test]
    fn map_needs_backend_send_fd() {
        let p = get_page_size();
        let (_w, state) = Window::new();
        let (mut frontend, backend) = channel(state, false);
        let file = memfd(p);
        let reply = thread::spawn(move || backend.shmem_map(&req(1, 0, p), &file).is_ok());
        frontend.handle_request().unwrap_err();
        assert!(!reply.join().unwrap());
    }
}
