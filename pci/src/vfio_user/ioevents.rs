// SPDX-License-Identifier: Apache-2.0

use std::io;
use std::os::fd::{FromRawFd, IntoRawFd};
use std::sync::Arc;

use hypervisor::{IoEventAddress, Vm};
use log::{error, info, warn};
use vfio_user::{
    Client, Error as VfioUserError, IOEVENTFD_FLAG_DATAMATCH, IOEVENTFD_FLAG_PIO,
    IOEVENTFD_FLAG_VIRTIO_CCW_NOTIFY, RegionIoFds, SubRegionIoFd,
};
use vmm_sys_util::eventfd::EventFd;

use crate::{PciBarConfiguration, PciBarRegionType};

/// An ioeventfd sub-region that passed [`check_sub_region`]. The fields come from
/// the vfio-user specification (vfio-user.rst, QEMU docs/interop/vfio-user.rst),
/// "Sub-Region IO FD info format (ioeventfd)".
#[derive(Debug, PartialEq, Eq)]
struct IoEventFdSpec {
    /// offset (entry offset 0): start of the sub-region within the region.
    offset: u64,
    /// size (entry offset 8), used as KVM_IOEVENTFD `len`: 0 (any access size),
    /// 1, 2, 4 or 8.
    len: u32,
    /// datamatch (entry offset 32), when flags (entry offset 24) has
    /// KVM_IOEVENTFD_FLAG_DATAMATCH.
    datamatch: Option<u64>,
    /// flags (entry offset 24) has KVM_IOEVENTFD_FLAG_PIO.
    pio: bool,
    /// fd_index (entry offset 16): the descriptor in the reply's ancillary data.
    fd_index: u32,
}

/// What a VFIO_USER_DEVICE_GET_REGION_IO_FDS request for one region gave.
#[derive(Debug)]
enum RegionIoFdsOutcome {
    /// A reply in the specification's form.
    Reply(RegionIoFds),
    /// A reply not in the specification's form (for example libvfio-user's
    /// 48-byte ioeventfd entries): the region stays trapped.
    Refused(&'static str),
    /// An error reply: the server provides no I/O fds for this region.
    Unsupported(u32),
}

fn region_io_fds_outcome(
    result: Result<RegionIoFds, VfioUserError>,
) -> Result<RegionIoFdsOutcome, VfioUserError> {
    match result {
        Ok(reply) => Ok(RegionIoFdsOutcome::Reply(reply)),
        Err(VfioUserError::InvalidReply(_, why)) => Ok(RegionIoFdsOutcome::Refused(why)),
        Err(VfioUserError::ErrorReply { errno, .. }) => Ok(RegionIoFdsOutcome::Unsupported(errno)),
        Err(e) => Err(e),
    }
}

/// Check a sub-region the server offered for a region of `region_size` bytes (an
/// I/O port BAR if `io_region`), received with `fds` descriptors. vfio-user.rst,
/// "VFIO_USER_DEVICE_GET_REGION_IO_FDS", leaves this to the client ("it is the
/// client's responsibility to verify the requested values"); the size and
/// datamatch rules are those of KVM_IOEVENTFD, to which "Sub-Region IO FD info
/// format (ioeventfd)" refers. `must_trap(offset, len)` says whether the VMM must
/// keep seeing accesses to a range.
fn check_sub_region(
    sub_region: &SubRegionIoFd,
    fds: usize,
    region_size: u64,
    io_region: bool,
    must_trap: impl Fn(u64, u64) -> bool,
) -> Result<IoEventFdSpec, String> {
    let (offset, size, fd_index, flags, datamatch) = match *sub_region {
        SubRegionIoFd::IoEventFd {
            offset,
            size,
            fd_index,
            flags,
            datamatch,
        } => (offset, size, fd_index, flags, datamatch),
        // "Sub-Region IO FD info format (ioregionfd)" needs KVM ioregionfd, which
        // is not in Linux.
        SubRegionIoFd::IoRegionFd { offset, .. } => {
            return Err(format!(
                "ioregionfd at {offset:#x}: not supported (KVM has no ioregionfd)"
            ));
        }
    };
    // "flags is any of" DATAMATCH, PIO, VIRTIO_CCW_NOTIFY.
    let known = IOEVENTFD_FLAG_DATAMATCH | IOEVENTFD_FLAG_PIO | IOEVENTFD_FLAG_VIRTIO_CCW_NOTIFY;
    if flags & !known != 0 {
        return Err(format!("flags {flags:#x}: not the specification's"));
    }
    // KVM_IOEVENTFD_FLAG_VIRTIO_CCW_NOTIFY is for s390 subchannels.
    if flags & IOEVENTFD_FLAG_VIRTIO_CCW_NOTIFY != 0 {
        return Err("VIRTIO_CCW_NOTIFY: s390 only".into());
    }
    let pio = flags & IOEVENTFD_FLAG_PIO != 0;
    if pio != io_region {
        return Err(format!(
            "PIO flag {} for {} BAR",
            if pio { "set" } else { "clear" },
            if io_region { "an I/O port" } else { "a memory" }
        ));
    }
    // KVM_IOEVENTFD: "len" of 0, 1, 2, 4 or 8; "size ... may be zero if the
    // access size is not relevant".
    let len = match size {
        0 | 1 | 2 | 4 | 8 => size as u32,
        _ => return Err(format!("size {size}: KVM takes 0, 1, 2, 4 or 8")),
    };
    let datamatch = if flags & IOEVENTFD_FLAG_DATAMATCH != 0 {
        if len == 0 {
            return Err("datamatch with size 0".into());
        }
        if len < 8 && datamatch >> (8 * len) != 0 {
            return Err(format!("datamatch {datamatch:#x} wider than {len} bytes"));
        }
        Some(datamatch)
    } else {
        None
    };
    // "fd_index is the index in the ancillary data of the FD".
    if fd_index as usize >= fds {
        return Err(format!("fd_index {fd_index} with {fds} descriptor(s)"));
    }
    // "the requested offset does not exceed the region's bounds". Size 0 names
    // the offset alone.
    if offset
        .checked_add(size.max(1))
        .is_none_or(|end| end > region_size)
    {
        return Err(format!(
            "{offset:#x}+{size:#x} outside the region of {region_size:#x} bytes"
        ));
    }
    // KVM matches size 0 on the address of an access of any width, so such an
    // entry must keep the widest one clear of what the VMM emulates.
    let span = if size == 0 {
        (region_size - offset).min(8)
    } else {
        size
    };
    if must_trap(offset, span) {
        return Err(format!(
            "{offset:#x}+{span:#x} overlaps a mapped area or the MSI-X table or PBA"
        ));
    }
    Ok(IoEventFdSpec {
        offset,
        len,
        datamatch,
        pio,
        fd_index,
    })
}

/// One line per region for its ioeventfds: how many of the `offered` sub-regions
/// were registered, how many descriptors the reply carried (at most the
/// client's max_msg_fds, vfio-user.rst "VFIO_USER_VERSION"), and the range of
/// datamatch values. A server that tells writes to one register apart by value
/// offers one sub-region and one eventfd per value at the same offset
/// ("Sub-Region IO FD info format (ioeventfd)", datamatch; "more than one
/// sub-region may share the same file descriptor", so sharing is optional).
fn region_io_fds_summary<'a>(
    offered: usize,
    fds: usize,
    registered: impl Iterator<Item = &'a IoEventFdSpec>,
) -> String {
    let registered: Vec<&IoEventFdSpec> = registered.collect();
    let datamatch: Vec<u64> = registered.iter().filter_map(|s| s.datamatch).collect();
    let mut line = format!(
        "{} of {offered} sub-region(s) registered as ioeventfds, {fds} descriptor(s) received",
        registered.len()
    );
    if let (Some(lo), Some(hi)) = (datamatch.iter().min(), datamatch.iter().max()) {
        line.push_str(&format!(
            ", {} with datamatch in [{lo:#x}, {hi:#x}]",
            datamatch.len()
        ));
    }
    line
}

struct Registration {
    spec: IoEventFdSpec,
    event: Arc<EventFd>,
    active: Option<IoEventAddress>,
}

pub(super) struct RegionEvents {
    device: String,
    pub(super) index: usize,
    vm: Arc<dyn Vm>,
    entries: Vec<Registration>,
    offered: usize,
    fds: usize,
    base: Option<u64>,
}

impl RegionEvents {
    /// Ask the server for the I/O fds of `bar`'s region. `None`: it offers none,
    /// or not in the specification's form, and the whole region stays trapped.
    pub(super) fn query(
        device: &str,
        vm: Arc<dyn Vm>,
        client: &mut Client,
        bar: &PciBarConfiguration,
        size: u64,
        must_trap: impl Fn(u64, u64) -> bool,
    ) -> Result<Option<Self>, VfioUserError> {
        let index = bar.idx();
        let reply = match region_io_fds_outcome(client.get_region_io_fds(index as u32))? {
            RegionIoFdsOutcome::Reply(reply) => reply,
            RegionIoFdsOutcome::Unsupported(errno) => {
                info!("{device}: region {index} provides no I/O fds (errno {errno})");
                return Ok(None);
            }
            RegionIoFdsOutcome::Refused(why) => {
                warn!("{device}: ignoring region {index} I/O fds: {why}");
                return Ok(None);
            }
        };
        if reply.sub_regions.is_empty() {
            return Ok(None);
        }
        let events: Vec<_> = reply
            .fds
            .into_iter()
            .map(|file| {
                // SAFETY: File transfers its sole ownership of a valid descriptor.
                // KVM checks that it is an eventfd when registering it.
                Arc::new(unsafe { EventFd::from_raw_fd(file.into_raw_fd()) })
            })
            .collect();
        let mut entries = Vec::new();
        for sub in &reply.sub_regions {
            let spec = match check_sub_region(
                sub,
                events.len(),
                size.min(bar.size()),
                bar.region_type() == PciBarRegionType::IoRegion,
                &must_trap,
            ) {
                Ok(spec) => spec,
                Err(reason) => {
                    warn!("{device}: skipping region {index} ioeventfd: {reason}");
                    continue;
                }
            };
            entries.push(Registration {
                event: Arc::clone(&events[spec.fd_index as usize]),
                spec,
                active: None,
            });
        }
        Ok(Some(Self {
            device: device.to_owned(),
            index,
            vm,
            entries,
            offered: reply.sub_regions.len(),
            fds: events.len(),
            base: None,
        }))
    }

    pub(super) fn unassign(&mut self) -> io::Result<Option<u64>> {
        for entry in &mut self.entries {
            if let Some(addr) = &entry.active {
                self.vm
                    .unregister_ioevent_exact(
                        &entry.event,
                        addr,
                        entry.spec.len,
                        entry.spec.datamatch,
                    )
                    .map_err(io::Error::other)?;
                entry.active = None;
            }
        }
        Ok(self.base.take())
    }

    pub(super) fn assign(&mut self, base: u64) {
        debug_assert!(self.base.is_none());
        self.base = Some(base);
        for entry in &mut self.entries {
            let spec = &entry.spec;
            let Some(addr) = base.checked_add(spec.offset) else {
                continue;
            };
            let address = if spec.pio {
                IoEventAddress::Pio(addr)
            } else {
                IoEventAddress::Mmio(addr)
            };
            // A refused registration leaves the existing trapped path intact.
            match self
                .vm
                .register_ioevent_exact(&entry.event, &address, spec.len, spec.datamatch)
            {
                Ok(()) => entry.active = Some(address),
                Err(e) => warn!(
                    "{}: region {} ioeventfd at {addr:#x} remains trapped: {e:?}",
                    self.device, self.index
                ),
            }
        }
    }

    pub(super) fn log_summary(&self) {
        info!(
            "{}: region {}: {}",
            self.device,
            self.index,
            region_io_fds_summary(
                self.offered,
                self.fds,
                self.entries
                    .iter()
                    .filter(|e| e.active.is_some())
                    .map(|e| &e.spec)
            )
        );
    }
}

impl Drop for RegionEvents {
    fn drop(&mut self) {
        if let Err(e) = self.unassign() {
            error!(
                "{}: failed to unregister region {} ioeventfds: {e:?}",
                self.device, self.index
            );
        }
    }
}

#[cfg(test)]
mod tests;
