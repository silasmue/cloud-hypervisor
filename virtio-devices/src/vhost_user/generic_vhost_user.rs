// Copyright 2019 Intel Corporation. All Rights Reserved.
// Copyright 2025 Demi Marie Obenour.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::{io, result};

use event_monitor::event;
use log::{error, info, warn};
use seccompiler::SeccompAction;
use std::os::fd::AsRawFd;

use vhost::vhost_user::message::{
    VhostUserConfigFlags, VhostUserMMap, VhostUserMMapFlags, VhostUserProtocolFeatures,
    VhostUserVirtioFeatures,
};
use vhost::vhost_user::{FrontendReqHandler, VhostUserFrontend, VhostUserFrontendReqHandler};
use vm_device::UserspaceMapping;
use vm_migration::protocol::MemoryRangeTable;
use vm_migration::{Migratable, MigratableError, Pausable, Snapshot, Snapshottable, Transportable};
use vmm_sys_util::eventfd::EventFd;

use super::vu_common_ctrl::VhostUserHandle;
use super::{Error, Result};
use crate::device::ActivationContext;
use crate::seccomp_filters::Thread;
use crate::vhost_user::{VhostUserCommon, VhostUserState};
use crate::{
    ActivateResult, GuestRegionMmap, VIRTIO_F_ACCESS_PLATFORM, VirtioCommon, VirtioDevice,
    VirtioInterrupt, VirtioInterruptType, VirtioSharedMemoryList,
};

pub type State = VhostUserState<()>;

/// The host-side window a backend may map into, as raw address and length.
/// Only set when SHARED MEMORY was negotiated and the VMM allocated a window.
#[derive(Copy, Clone)]
struct ShmemWindow {
    addr: u64,
    len: u64,
}

struct BackendReqHandler {
    interrupt_cb: Arc<dyn VirtioInterrupt>,
    shmem: Option<ShmemWindow>,
}

impl BackendReqHandler {
    /// Bounds-check a backend request against the window. The backend is not
    /// trusted: it may ask for an offset or length outside the window, which
    /// would make us mmap over unrelated VMM memory.
    fn window_target(&self, req: &VhostUserMMap) -> io::Result<u64> {
        let w = self
            .shmem
            .ok_or_else(|| io::Error::from_raw_os_error(libc::EINVAL))?;
        let (offset, len) = (req.shm_offset, req.len);
        let end = offset
            .checked_add(len)
            .ok_or_else(|| io::Error::from_raw_os_error(libc::EINVAL))?;
        if len == 0 || end > w.len {
            let wlen = w.len;
            error!("shmem request {offset:#x}+{len:#x} outside window of {wlen:#x}");
            return Err(io::Error::from_raw_os_error(libc::EINVAL));
        }
        Ok(w.addr + offset)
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

    /// Map a backend-provided fd into the device's shared memory window, so
    /// the guest can reach host memory through the device's PCI BAR.
    fn shmem_map(&self, req: &VhostUserMMap, fd: &dyn AsRawFd) -> io::Result<u64> {
        let target = self.window_target(req)?;
        let prot = if req.flags & VhostUserMMapFlags::WRITABLE.bits() != 0 {
            libc::PROT_READ | libc::PROT_WRITE
        } else {
            libc::PROT_READ
        };
        // SAFETY: `target`..`target + len` lies inside the window we allocated
        // and still own (checked above), so MAP_FIXED replaces only our own
        // PROT_NONE placeholder.
        let addr = unsafe {
            libc::mmap(
                target as *mut libc::c_void,
                req.len as usize,
                prot,
                libc::MAP_SHARED | libc::MAP_FIXED,
                fd.as_raw_fd(),
                req.fd_offset as libc::off_t,
            )
        };
        if addr == libc::MAP_FAILED {
            let e = io::Error::last_os_error();
            let len = req.len;
            error!("shmem_map at {target:#x} len {len:#x} failed: {e}");
            return Err(e);
        }
        Ok(0)
    }

    /// Undo a mapping by laying an anonymous PROT_NONE region back over it.
    /// Plain munmap would punch a hole in the window that a later map could
    /// not fill with MAP_FIXED reliably.
    fn shmem_unmap(&self, req: &VhostUserMMap) -> io::Result<u64> {
        let target = self.window_target(req)?;
        // SAFETY: same as above -- the range is inside our own window.
        let addr = unsafe {
            libc::mmap(
                target as *mut libc::c_void,
                req.len as usize,
                libc::PROT_NONE,
                libc::MAP_ANONYMOUS | libc::MAP_PRIVATE | libc::MAP_FIXED,
                -1,
                0,
            )
        };
        if addr == libc::MAP_FAILED {
            let e = io::Error::last_os_error();
            let len = req.len;
            error!("shmem_unmap at {target:#x} len {len:#x} failed: {e}");
            return Err(e);
        }
        Ok(0)
    }
}

pub struct GenericVhostUser {
    vu_common: VhostUserCommon,
    id: String,
    // Hold ownership of the memory that is allocated for the device
    // which will be automatically dropped when the device is dropped
    cache: Option<VirtioSharedMemoryList>,
    shmem_sizes: Vec<u64>,
    seccomp_action: SeccompAction,
    exit_evt: EventFd,
    access_platform_enabled: bool,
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
    ) -> Result<GenericVhostUser> {
        // Calculate the actual number of queues needed.
        let num_queues = request_queue_sizes.len();

        // Connect to the vhost-user socket.
        let mut vu = VhostUserHandle::connect_vhost_user(
            false,
            path,
            num_queues as u64,
            false,
            &exit_evt,
            |_| Ok(()),
        )?;

        // Filled during negotiation when the backend asks for host-visible
        // shared memory. Stays empty on the restore path: a restored device
        // already has its window, re-negotiating it would fight the snapshot.
        let mut shmem_sizes: Vec<u64> = Vec::new();

        let (
            avail_features,
            acked_features,
            acked_protocol_features,
            vu_num_queues,
            paused,
            vring_bases,
        ) = if let Some(state) = state {
            info!("Restoring generic vhost-user {id}");
            vu.set_protocol_features_vhost_user(
                state.acked_features,
                state.acked_protocol_features,
            )?;

            vu.restore_state(&state)?;

            (
                state.avail_features,
                state.acked_features,
                state.acked_protocol_features,
                state.vu_num_queues,
                true,
                state.vring_bases,
            )
        } else {
            let avail_protocol_features = VhostUserProtocolFeatures::CONFIG
                | VhostUserProtocolFeatures::MQ
                | VhostUserProtocolFeatures::CONFIGURE_MEM_SLOTS
                | VhostUserProtocolFeatures::REPLY_ACK
                | VhostUserProtocolFeatures::INFLIGHT_SHMFD
                | VhostUserProtocolFeatures::LOG_SHMFD
                | VhostUserProtocolFeatures::DEVICE_STATE
                | VhostUserProtocolFeatures::SHMEM
                | VhostUserProtocolFeatures::BACKEND_REQ;

            // DEFAULT_VIRTIO_FEATURES carries only transport bits (28..=38).
            // Bits 0..=23 are DEVICE SPECIFIC (virtio 1.4 sec 6), and the
            // generic device -- which is generic precisely because it does not
            // interpret its device_type -- cannot enumerate them.
            //
            // It does not have to. Negotiation is `avail & backend`
            // (vu_common_ctrl.rs::negotiate_features_vhost_user), so offering
            // the whole device-specific range delegates the choice to the only
            // party that knows what the bits mean: the backend. A bit the
            // backend does not advertise is never acked.
            //
            // Without this a virtio-gpu backend reaches the guest stripped:
            // measured, the guest kernel printed
            //     [drm] features: -virgl -edid -resource_blob -host_visible
            //     [drm] features: -context_init
            //     [drm] number of cap sets: 0
            // i.e. a 2D framebuffer and no path to virgl or Venus at all.
            //
            // Safe for virtio-nvrm by construction, not by hope: that backend
            // advertises 28, 30 and 32 only (crates/vhost-user-nvrm/src/nvrm.rs
            // ::features), so the added mask ANDs to zero and acked_features is
            // bit-identical to before.
            const VIRTIO_DEVICE_SPECIFIC_FEATURES: u64 = (1 << 24) - 1;
            let avail_features = super::DEFAULT_VIRTIO_FEATURES | VIRTIO_DEVICE_SPECIFIC_FEATURES;

            let (acked_features, acked_protocol_features) =
                vu.negotiate_features_vhost_user(avail_features, avail_protocol_features)?;

            let backend_num_queues =
                if acked_protocol_features & VhostUserProtocolFeatures::MQ.bits() != 0 {
                    vu.socket_handle()
                        .get_queue_num()
                        .map_err(Error::VhostUserGetQueueMaxNum)? as usize
                } else {
                    num_queues
                };

            if num_queues > backend_num_queues {
                error!(
                    "generic vhost-user requested too many queues ({num_queues}) \
since the backend only supports {backend_num_queues}\n",
                );
                return Err(Error::BadQueueNum);
            }

            // Ask the backend how much host-visible window it wants. The VMM
            // allocates it afterwards and hands it back via set_cache(); the
            // sizes must be known before the PCI BAR is laid out.
            if acked_protocol_features & VhostUserProtocolFeatures::SHMEM.bits() != 0 {
                let cfg = vu
                    .socket_handle()
                    .get_shmem_config()
                    .map_err(Error::VhostUserGetShmemConfig)?;
                let n = (cfg.nregions as usize).min(cfg.memory_sizes.len());
                shmem_sizes = cfg.memory_sizes[..n].to_vec();
                info!(
                    "generic vhost-user: backend requests {n} shared memory region(s): {shmem_sizes:?}"
                );
            }

            (
                acked_features,
                // If part of the available features that have been acked, the
                // PROTOCOL_FEATURES bit must be already set through the VIRTIO
                // acked features as we know the guest would never ack it, thus
                // the feature would be lost.
                acked_features & VhostUserVirtioFeatures::PROTOCOL_FEATURES.bits(),
                acked_protocol_features,
                num_queues,
                false,
                None,
            )
        };

        Ok(GenericVhostUser {
            vu_common: VhostUserCommon {
                virtio_common: VirtioCommon {
                    device_type,
                    avail_features,
                    acked_features,
                    queue_sizes: request_queue_sizes,
                    paused_sync: Some(Arc::new(Barrier::new(2))),
                    min_queues: 1,
                    paused: Arc::new(AtomicBool::new(paused)),
                    ..Default::default()
                },
                vu: Some(Arc::new(Mutex::new(vu))),
                acked_protocol_features,
                socket_path: path.to_string(),
                vu_num_queues,
                vring_bases,
                ..Default::default()
            },
            id,
            cache,
            shmem_sizes,
            seccomp_action,
            exit_evt,
            access_platform_enabled,
            cfg_warning: AtomicBool::new(false),
        })
    }

    /// Window sizes the backend asked for during negotiation, one per region.
    /// Empty when SHARED MEMORY was not negotiated. The VMM allocates these
    /// and calls [`Self::set_cache`] before the device is activated.
    pub fn shmem_sizes(&self) -> &[u64] {
        &self.shmem_sizes
    }

    /// Hand the device the window the VMM allocated for it.
    pub fn set_cache(&mut self, cache: VirtioSharedMemoryList) {
        self.cache = Some(cache);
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
        let mut features = self.vu_common.virtio_common.avail_features;
        if self.access_platform_enabled {
            features |= 1u64 << VIRTIO_F_ACCESS_PLATFORM;
        }
        features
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
        if let Err(e) = self
            .vu_common
            .vu
            .as_ref()
            .unwrap()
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
            panic!("Failed getting generic vhost-user configuration: {e}");
        }
    }

    fn write_config(&mut self, offset: u64, data: &[u8]) {
        if (VhostUserProtocolFeatures::CONFIG.bits() & self.vu_common.acked_protocol_features) == 0
        {
            self.warn_no_config_access();
            return;
        }
        if let Err(e) = self
            .vu_common
            .vu
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .socket_handle()
            .set_config(
                offset.try_into().unwrap(),
                VhostUserConfigFlags::WRITABLE,
                data,
            )
        {
            panic!("Failed setting generic vhost-user configuration: {e}");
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
            .activate(&queues, interrupt_cb.clone())?;

        let has_backend_req = self.vu_common.acked_protocol_features
            & VhostUserProtocolFeatures::BACKEND_REQ.bits()
            != 0;

        let backend_req_handler = has_backend_req
            .then(|| {
                let mut handler = FrontendReqHandler::new(Arc::new(BackendReqHandler {
                    interrupt_cb: interrupt_cb.clone(),
                    shmem: self.cache.as_ref().map(|c| ShmemWindow {
                        addr: c.mapping.as_ptr() as u64,
                        len: c.mapping.size() as u64,
                    }),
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
            interrupt_cb.clone(),
            self.vu_common.virtio_common.acked_features,
            backend_req_handler,
            kill_evt,
            pause_evt,
        )?;

        let paused = self.vu_common.virtio_common.paused.clone();
        let paused_sync = self.vu_common.virtio_common.paused_sync.clone();

        self.vu_common.spawn_worker(
            &self.id,
            &self.seccomp_action,
            Thread::VirtioGenericVhostUser,
            &self.exit_evt,
            device_status.clone(),
            interrupt_cb.clone(),
            move || handler.run(&paused, paused_sync.as_ref().unwrap()),
        )?;

        event!("virtio-device", "activated", "id", &self.id);
        Ok(())
    }

    fn reset(&mut self) {
        self.vu_common.reset(&self.id);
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

    fn add_memory_region(
        &mut self,
        region: &Arc<GuestRegionMmap>,
    ) -> result::Result<(), crate::Error> {
        self.vu_common.add_memory_region(region)
    }

    fn userspace_mappings(&self) -> Vec<UserspaceMapping> {
        let mut mappings = Vec::new();
        if let Some(cache) = self.cache.as_ref() {
            mappings.push(UserspaceMapping {
                mem_slot: cache.mem_slot,
                addr: cache.addr,
                mapping: cache.mapping.clone(),
                mergeable: false,
            });
        }

        mappings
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

    fn start_migration(&mut self) -> result::Result<(), MigratableError> {
        self.vu_common.start_migration()
    }

    fn complete_migration(&mut self) -> result::Result<(), MigratableError> {
        self.vu_common.complete_migration()
    }
}
