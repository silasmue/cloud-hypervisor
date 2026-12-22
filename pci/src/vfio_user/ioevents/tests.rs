// SPDX-License-Identifier: Apache-2.0

use super::*;

fn ioeventfd(offset: u64, size: u64, fd_index: u32, flags: u32, datamatch: u64) -> SubRegionIoFd {
    SubRegionIoFd::IoEventFd {
        offset,
        size,
        fd_index,
        flags,
        datamatch,
    }
}

// A 16 MiB memory BAR, one descriptor received, nothing mapped.
fn check(sub_region: &SubRegionIoFd) -> Result<IoEventFdSpec, String> {
    check_sub_region(sub_region, 1, 0x100_0000, false, |_, _| false)
}

#[test]
fn sub_region_is_used_as_offered() {
    assert_eq!(
        check(&ioeventfd(0xbb_0090, 4, 0, 0, 0)),
        Ok(IoEventFdSpec {
            offset: 0xbb_0090,
            len: 4,
            datamatch: None,
            pio: false,
            fd_index: 0,
        })
    );
    assert_eq!(
        check(&ioeventfd(0x90, 2, 0, IOEVENTFD_FLAG_DATAMATCH, 0xffff)),
        Ok(IoEventFdSpec {
            offset: 0x90,
            len: 2,
            datamatch: Some(0xffff),
            pio: false,
            fd_index: 0,
        })
    );
    // Without the flag the datamatch field is not used; size 0 is any size.
    assert_eq!(
        check(&ioeventfd(0x90, 0, 0, 0, 0x1234)).unwrap().datamatch,
        None
    );
    assert_eq!(
        check(&ioeventfd(
            0xff_fff8,
            8,
            0,
            IOEVENTFD_FLAG_DATAMATCH,
            u64::MAX
        ))
        .unwrap()
        .len,
        8
    );
    // Size 0 names one address, up to the last byte of the region.
    assert_eq!(check(&ioeventfd(0xff_ffff, 0, 0, 0, 0)).unwrap().len, 0);
    // PIO on an I/O port BAR.
    assert!(
        check_sub_region(
            &ioeventfd(4, 1, 0, IOEVENTFD_FLAG_PIO, 0),
            1,
            0x100,
            true,
            |_, _| false
        )
        .unwrap()
        .pio
    );
}

#[test]
fn sub_region_is_refused() {
    let refused = [
        (
            SubRegionIoFd::IoRegionFd {
                offset: 0,
                size: 4,
                fd_index: 0,
                flags: 0,
                user_data: 0,
            },
            "ioregionfd",
        ),
        // KVM_IOEVENTFD_FLAG_DEASSIGN is not a sub-region flag.
        (ioeventfd(0, 4, 0, 1 << 2, 0), "flags 0x4"),
        (
            ioeventfd(0, 4, 0, IOEVENTFD_FLAG_VIRTIO_CCW_NOTIFY, 0),
            "VIRTIO_CCW_NOTIFY",
        ),
        (ioeventfd(0, 4, 0, IOEVENTFD_FLAG_PIO, 0), "PIO flag set"),
        (ioeventfd(0, 3, 0, 0, 0), "size 3"),
        (ioeventfd(0, 0x1000, 0, 0, 0), "size 4096"),
        (
            ioeventfd(0, 0, 0, IOEVENTFD_FLAG_DATAMATCH, 0),
            "datamatch with size 0",
        ),
        (
            ioeventfd(0, 2, 0, IOEVENTFD_FLAG_DATAMATCH, 0x1_0000),
            "wider than 2 bytes",
        ),
        (ioeventfd(0, 4, 1, 0, 0), "fd_index 1"),
        // libvfio-user's index for a sub-region without a descriptor.
        (ioeventfd(0, 4, u32::MAX, 0, 0), "fd_index 4294967295"),
        (ioeventfd(0xff_fffe, 4, 0, 0, 0), "outside"),
        (ioeventfd(0x100_0000, 0, 0, 0, 0), "outside"),
        (ioeventfd(u64::MAX, 8, 0, 0, 0), "outside"),
    ];
    for (sub_region, why) in refused {
        let e = check(&sub_region).unwrap_err();
        assert!(e.contains(why), "{e:?} does not say {why:?}");
    }

    // A range the VMM must keep trapping (mapped, or MSI-X).
    let trapped = |offset: u64, len: u64| offset < 0x3000 && 0x2000 < offset + len;
    let at = |offset, size| {
        check_sub_region(
            &ioeventfd(offset, size, 0, 0, 0),
            1,
            0x1_0000,
            false,
            trapped,
        )
    };
    assert!(at(0x1ffe, 4).unwrap_err().contains("overlaps"));
    assert!(at(0x2ffc, 4).unwrap_err().contains("overlaps"));
    at(0x1ffc, 4).unwrap();
    at(0x3000, 4).unwrap();
    // Size 0 also takes an 8-byte access that reaches into the range.
    assert!(at(0x1ffc, 0).unwrap_err().contains("overlaps"));
    at(0x1ff8, 0).unwrap();
}

/// A reply payload, byte by byte per vfio-user.rst,
/// "VFIO_USER_DEVICE_GET_REGION_IO_FDS", "Reply": argsz 0, flags 4, index 8,
/// count 12, sub-regions from 16.
fn reply(argsz: u32, count: u32, entries: &[u8]) -> Vec<u8> {
    let mut payload = Vec::new();
    for field in [argsz, 0, 0, count] {
        payload.extend_from_slice(&field.to_ne_bytes());
    }
    payload.extend_from_slice(entries);
    payload
}

#[test]
fn reply_in_the_specification_layout_is_used() {
    // "Sub-Region IO FD info format (ioeventfd)": offset 0, size 8, fd_index
    // 16, type 20, flags 24, padding 28, datamatch 32; 40 bytes.
    let mut entry = [0u8; 40];
    entry[0..8].copy_from_slice(&0xbb_0090u64.to_ne_bytes());
    entry[8..16].copy_from_slice(&4u64.to_ne_bytes());
    entry[24..28].copy_from_slice(&IOEVENTFD_FLAG_DATAMATCH.to_ne_bytes());
    entry[32..40].copy_from_slice(&7u64.to_ne_bytes());
    let parsed = vfio_user::parse_region_io_fds_reply(656, 0, &reply(56, 1, &entry));
    let Ok(vfio_user::RegionIoFdsReply::Complete { sub_regions }) = parsed else {
        panic!("{parsed:?}");
    };
    assert_eq!(
        check(&sub_regions[0]),
        Ok(IoEventFdSpec {
            offset: 0xbb_0090,
            len: 4,
            datamatch: Some(7),
            pio: false,
            fd_index: 0,
        })
    );
}

/// libvfio-user (include/vfio-user.h:178-187 at 803924493a7c) sends 48-byte
/// ioeventfd entries: gpa_offset 0, size 8, fd_index 16, type 20, flags 24,
/// shadow_mem_fd_index 28, shadow_offset 32, datamatch 40. The reply is
/// refused and the region stays trapped; no ioeventfd is registered.
#[test]
fn libvfio_user_reply_keeps_the_region_trapped() {
    let mut entry = [0u8; 48];
    entry[0..8].copy_from_slice(&0xbb_0090u64.to_ne_bytes());
    entry[8..16].copy_from_slice(&4u64.to_ne_bytes());
    entry[24..28].copy_from_slice(&IOEVENTFD_FLAG_DATAMATCH.to_ne_bytes());
    entry[40..48].copy_from_slice(&7u64.to_ne_bytes());
    let parsed = vfio_user::parse_region_io_fds_reply(656, 0, &reply(64, 1, &entry));
    let result = parsed.map(|_| -> RegionIoFds { panic!("accepted a 48-byte entry") });
    assert!(matches!(
        region_io_fds_outcome(result),
        Ok(RegionIoFdsOutcome::Refused(_))
    ));

    // An error reply means the server has none for this region.
    assert!(matches!(
        region_io_fds_outcome(Err(VfioUserError::ErrorReply {
            command: vfio_user::Command::GetRegionIoFds,
            errno: 0,
        })),
        Ok(RegionIoFdsOutcome::Unsupported(0))
    ));
}

/// A server that tells the values written to one register apart: as many
/// ioeventfd entries at one offset as the reply may carry descriptors
/// (SCM_MAX_FD, the client's max_msg_fds), each with DATAMATCH, its own
/// datamatch and its own fd_index. Every entry passes the checks with the
/// descriptors received; an fd_index beyond them does not.
#[test]
fn datamatch_entries_at_one_offset_are_used() {
    let n = vfio_user::CLIENT_MAX_MSG_FDS;
    assert_eq!(n, vfio_user::SCM_MAX_FD);
    let mut entries = Vec::new();
    for i in 0..n {
        // "Sub-Region IO FD info format (ioeventfd)": offset 0, size 8,
        // fd_index 16, type 20 (0), flags 24, padding 28, datamatch 32.
        let mut entry = [0u8; 40];
        entry[0..8].copy_from_slice(&0xbb_0090u64.to_ne_bytes());
        entry[8..16].copy_from_slice(&4u64.to_ne_bytes());
        entry[16..20].copy_from_slice(&i.to_ne_bytes());
        entry[24..28].copy_from_slice(&IOEVENTFD_FLAG_DATAMATCH.to_ne_bytes());
        entry[32..40].copy_from_slice(&(0xca70_0000 + u64::from(i)).to_ne_bytes());
        entries.extend_from_slice(&entry);
    }
    let argsz = 16 + 40 * n;
    let parsed = vfio_user::parse_region_io_fds_reply(argsz, 0, &reply(argsz, n, &entries));
    let Ok(vfio_user::RegionIoFdsReply::Complete { sub_regions }) = parsed else {
        panic!("{parsed:?}");
    };
    let specs: Vec<IoEventFdSpec> = sub_regions
        .iter()
        .map(|s| check_sub_region(s, n as usize, 0x100_0000, false, |_, _| false).unwrap())
        .collect();
    for (i, spec) in specs.iter().enumerate() {
        assert_eq!(
            *spec,
            IoEventFdSpec {
                offset: 0xbb_0090,
                len: 4,
                datamatch: Some(0xca70_0000 + i as u64),
                pio: false,
                fd_index: i as u32,
            }
        );
    }
    assert_eq!(
        region_io_fds_summary(n as usize, n as usize, specs.iter()),
        "253 of 253 sub-region(s) registered as ioeventfds, 253 descriptor(s) received, 253 with datamatch in [0xca700000, 0xca7000fc]"
    );
    // One descriptor fewer than the entries name: the last entry is not used.
    let e = check_sub_region(&sub_regions[252], 252, 0x100_0000, false, |_, _| false).unwrap_err();
    assert!(e.contains("fd_index 252 with 252 descriptor(s)"), "{e}");
    // Without datamatch the summary says nothing about it.
    let wildcard = check(&ioeventfd(0xbb_0090, 4, 0, 0, 0)).unwrap();
    assert_eq!(
        region_io_fds_summary(1, 1, [&wildcard].into_iter()),
        "1 of 1 sub-region(s) registered as ioeventfds, 1 descriptor(s) received"
    );
}

#[cfg(feature = "kvm")]
#[test]
fn region_io_fds_over_socket_follow_bar() {
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    // The test client owns its socket and exposes no read timeout.
    let (done, wait) = mpsc::channel();
    let test = thread::spawn(move || {
        exercise_region_io_fds();
        done.send(()).unwrap();
    });
    wait.recv_timeout(Duration::from_secs(10)).unwrap();
    test.join().unwrap();
}

#[cfg(feature = "kvm")]
fn exercise_region_io_fds() {
    use std::fs::File;
    use std::os::fd::OwnedFd;
    use std::thread;

    use vfio_bindings::bindings::vfio::{
        VFIO_REGION_INFO_FLAG_READ, VFIO_REGION_INFO_FLAG_WRITE, vfio_region_info,
    };
    use vfio_user::{
        DmaMapFlags, DmaUnmapFlags, IoEventFdSubRegion, Server, ServerBackend, ServerRegion,
    };
    use vmm_sys_util::tempdir::TempDir;

    struct NullBackend;

    impl ServerBackend for NullBackend {
        fn region_read(&mut self, _: u32, _: u64, _: &mut [u8]) -> Result<(), io::Error> {
            Ok(())
        }
        fn region_write(&mut self, _: u32, _: u64, _: &[u8]) -> Result<(), io::Error> {
            Ok(())
        }
        fn dma_map(
            &mut self,
            _: DmaMapFlags,
            _: u64,
            _: u64,
            _: u64,
            _: Option<File>,
        ) -> Result<(), io::Error> {
            Ok(())
        }
        fn dma_unmap(&mut self, _: DmaUnmapFlags, _: u64, _: u64) -> Result<(), io::Error> {
            Ok(())
        }
        fn reset(&mut self) -> Result<(), io::Error> {
            Ok(())
        }
        fn set_irqs(
            &mut self,
            _: u32,
            _: u32,
            _: u32,
            _: u32,
            _: Vec<File>,
        ) -> Result<(), io::Error> {
            Ok(())
        }
    }

    fn region(index: u32, size: u64) -> ServerRegion {
        ServerRegion {
            region_info: vfio_region_info {
                argsz: size_of::<vfio_region_info>() as u32,
                flags: VFIO_REGION_INFO_FLAG_READ | VFIO_REGION_INFO_FLAG_WRITE,
                index,
                size,
                ..Default::default()
            },
            sparse_areas: Vec::new(),
            mmap_fd: None,
        }
    }

    let dir = TempDir::new_with_prefix("/tmp/vfio-event-").unwrap();
    let path = dir.as_path().join("socket");
    let mut server = Server::new(
        &path,
        false,
        Vec::new(),
        vec![region(0, 0x1000), region(1, 0x1000)],
    )
    .unwrap();
    for token in 0..253 {
        let event = EventFd::new(libc::EFD_NONBLOCK).unwrap();
        // SAFETY: into_raw_fd transfers the live eventfd into OwnedFd.
        let fd = unsafe { OwnedFd::from_raw_fd(event.into_raw_fd()) };
        server
            .add_ioeventfd(
                0,
                IoEventFdSubRegion {
                    offset: 0x90,
                    size: 4,
                    flags: IOEVENTFD_FLAG_DATAMATCH,
                    datamatch: token,
                    fd: Arc::new(fd),
                },
            )
            .unwrap();
    }
    let worker = thread::spawn(move || server.run(&mut NullBackend));
    let mut client = Client::new(&path).unwrap();
    let vm = hypervisor::new()
        .unwrap()
        .create_vm(hypervisor::HypervisorVmConfig::default())
        .unwrap();
    let bar = PciBarConfiguration::default().set_index(0).set_size(0x1000);
    let query = |client: &mut Client, bar: &_, must_trap: &dyn Fn(u64, u64) -> bool| {
        RegionEvents::query("test", Arc::clone(&vm), client, bar, 0x1000, must_trap).unwrap()
    };
    // A region without sub-regions, and an index the server refuses.
    for index in [1, 2] {
        let bar = PciBarConfiguration::default()
            .set_index(index)
            .set_size(0x1000);
        assert!(query(&mut client, &bar, &|_, _| false).is_none());
    }
    let trapped = query(&mut client, &bar, &|offset, len| {
        assert_eq!((offset, len), (0x90, 4));
        true
    })
    .unwrap();
    assert!(trapped.entries.is_empty());
    let mut events = query(&mut client, &bar, &|_, _| false).unwrap();
    assert_eq!(
        (events.offered, events.fds, events.entries.len()),
        (253, 253, 253)
    );
    assert!(events.entries.iter().all(|entry| entry.active.is_none()));
    let probe = EventFd::new(libc::EFD_NONBLOCK).unwrap();
    let check_free = |base: u64| {
        let addr = IoEventAddress::Mmio(base + 0x90);
        vm.register_ioevent_exact(&probe, &addr, 4, Some(252))
            .unwrap();
        vm.unregister_ioevent_exact(&probe, &addr, 4, Some(252))
            .unwrap();
    };
    for base in [0x10000, 0x20000] {
        check_free(base);
        events.assign(base);
        assert!(events.entries.iter().all(|e| e.active.is_some()));
        vm.register_ioevent_exact(&probe, &IoEventAddress::Mmio(base + 0x90), 4, Some(252))
            .unwrap_err();
        if base == 0x10000 {
            assert_eq!(events.unassign().unwrap(), Some(base));
            check_free(base);
        }
    }
    drop(events);
    check_free(0x20000);
    client.shutdown().unwrap();
    worker.join().unwrap().unwrap();
}
