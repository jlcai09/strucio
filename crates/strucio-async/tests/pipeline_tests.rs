use std::fs;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use flate2::read::GzDecoder;
use strucio_async::{AsyncWriter, BackpressurePolicy, ExportJob, JobState, PushError};
use strucio_core::{
    AseTrajReader, Compression, ExportOptions, ExtXyzReader, FormatKind, Frame, FrameSelection,
    StrucioError, export_frames_sync,
};
use tempfile::tempdir;

fn make_frame(i: usize) -> Frame {
    Frame {
        numbers: vec![6, 1, 1],
        positions: vec![
            0.0,
            0.0,
            i as f64 * 0.01,
            0.6,
            0.2,
            i as f64 * 0.01,
            -0.6,
            0.2,
            i as f64 * 0.01,
        ],
        cell: Some([10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0]),
        pbc: [true, true, true],
        energy: Some(-(i as f64)),
        forces: Some(vec![0.1 * (i as f64), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ..Frame::default()
    }
}

fn count_tmp_files(dir: &std::path::Path) -> usize {
    fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains(".tmp"))
        .count()
}

#[test]
fn multi_worker_preserves_order_and_filters() {
    let dir = tempdir().unwrap();
    let out = dir.path().join("ordered.extxyz");
    let frames: Vec<Frame> = (0..60).map(make_frame).collect();

    let mut opts = ExportOptions::new(FormatKind::ExtXyz);
    opts.workers = 4;
    opts.max_inflight_bytes = 256 * 1024;
    opts.energy_max = Some(-10.0); // keeps i >= 10

    let job = ExportJob::from_frames(frames, &out, opts).unwrap();
    let res = job.wait().unwrap();
    assert_eq!(res.frames_written, 50);
    assert!(res.bytes_written > 0);
    assert_eq!(count_tmp_files(dir.path()), 0);

    let reader = ExtXyzReader::open(&out, None).unwrap();
    assert_eq!(reader.len(), 50);
    let mut prev_e = f64::INFINITY;
    for i in 0..reader.len() {
        let e = reader.read_frame(i as i64).unwrap().energy.unwrap();
        assert!(e <= prev_e);
        prev_e = e;
    }
}

#[test]
fn from_file_streams_gzip_zstd_and_traj_roundtrips() {
    let dir = tempdir().unwrap();
    let src = dir.path().join("src.extxyz");
    let frames: Vec<Frame> = (0..40).map(make_frame).collect();
    let mut sync_opts = ExportOptions::new(FormatKind::ExtXyz);
    sync_opts.atomic = true;
    export_frames_sync(&frames, &src, &sync_opts, None).unwrap();

    // 1. Streaming extxyz -> extxyz.gz (zlib-rs)
    let out_gz = dir.path().join("out.extxyz.gz");
    let mut gz_opts = ExportOptions::new(FormatKind::ExtXyz);
    gz_opts.compression = Compression::Gzip;
    gz_opts.workers = 3;
    let res_gz = ExportJob::from_file(&src, &out_gz, gz_opts)
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(res_gz.frames_written, 40);
    let gz_bytes = fs::read(&out_gz).unwrap();
    let mut dec = GzDecoder::new(&gz_bytes[..]);
    let mut plain = String::new();
    std::io::Read::read_to_string(&mut dec, &mut plain).unwrap();
    let plain_path = dir.path().join("decoded_gz.extxyz");
    fs::write(&plain_path, plain).unwrap();
    assert_eq!(ExtXyzReader::open(&plain_path, None).unwrap().len(), 40);

    // 2. Streaming extxyz -> extxyz.zst with Range selection
    let out_zst = dir.path().join("out.extxyz.zst");
    let mut zst_opts = ExportOptions::new(FormatKind::ExtXyz);
    zst_opts.compression = Compression::Zstd(1);
    zst_opts.workers = 2;
    zst_opts.selection = FrameSelection::Range {
        start: Some(0),
        stop: Some(40),
        step: 2,
    };
    let res_zst = ExportJob::from_file(&src, &out_zst, zst_opts)
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(res_zst.frames_written, 20);
    let zst_bytes = fs::read(&out_zst).unwrap();
    let dec_zst = zstd::stream::decode_all(&zst_bytes[..]).unwrap();
    let zst_plain = dir.path().join("decoded_zst.extxyz");
    fs::write(&zst_plain, dec_zst).unwrap();
    assert_eq!(ExtXyzReader::open(&zst_plain, None).unwrap().len(), 20);

    // 3. Streaming extxyz -> ASE .traj (atomic)
    let out_traj = dir.path().join("out.traj");
    let mut traj_opts = ExportOptions::new(FormatKind::AseTraj);
    traj_opts.atomic = true;
    let res_traj = ExportJob::from_file(&src, &out_traj, traj_opts)
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(res_traj.frames_written, 40);
    assert!(res_traj.bytes_written > 0);
    let traj_reader = AseTrajReader::open(&out_traj, None).unwrap();
    assert_eq!(traj_reader.len(), 40);
    assert_eq!(traj_reader.energies(None).unwrap()[39], Some(-39.0));
    assert_eq!(count_tmp_files(dir.path()), 0);
}

#[test]
fn duplicate_and_negative_selections_match_sync_export() {
    let dir = tempdir().unwrap();
    let frames: Vec<Frame> = (0..4).map(make_frame).collect();
    let sync_path = dir.path().join("sync.extxyz");
    let async_path = dir.path().join("async.extxyz");

    let mut opts = ExportOptions::new(FormatKind::ExtXyz);
    opts.selection = FrameSelection::Indices(vec![0, 0, 2, -1, 2]);
    opts.workers = 3;

    export_frames_sync(&frames, &sync_path, &opts, None).unwrap();
    let res = ExportJob::from_frames(frames.clone(), &async_path, opts.clone())
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(res.frames_written, 5);
    assert_eq!(fs::read(&sync_path).unwrap(), fs::read(&async_path).unwrap());

    // POSCAR with duplicate selection [0, 0] must fail (2 frames != 1).
    let poscar_src = dir.path().join("POSCAR");
    let mut p_write = ExportOptions::new(FormatKind::Poscar);
    p_write.selection = FrameSelection::Single(0);
    export_frames_sync(&frames, &poscar_src, &p_write, None).unwrap();

    let poscar_out = dir.path().join("POSCAR_dup");
    let mut p_dup = ExportOptions::new(FormatKind::Poscar);
    p_dup.selection = FrameSelection::Indices(vec![0, 0]);
    let err = ExportJob::from_file(&poscar_src, &poscar_out, p_dup)
        .unwrap()
        .wait()
        .unwrap_err();
    assert!(!err.is_cancelled());
    assert!(!poscar_out.exists());
}

#[test]
fn reader_error_after_valid_frames_preserves_existing_destination() {
    let dir = tempdir().unwrap();
    let src = dir.path().join("broken.extxyz");
    let out = dir.path().join("dest.extxyz");
    fs::write(&out, b"SENTINEL_ORIGINAL").unwrap();

    // Write 3 valid frames followed by a corrupted 4th frame header that fails scan.
    let frames: Vec<Frame> = (0..3).map(make_frame).collect();
    export_frames_sync(&frames, &src, &ExportOptions::new(FormatKind::ExtXyz), None).unwrap();
    let mut bytes = fs::read(&src).unwrap();
    bytes.extend_from_slice(b"NOT_A_NUMBER\ncomment\nC 0 0 0\n");
    fs::write(&src, bytes).unwrap();

    let err = ExportJob::from_file(&src, &out, ExportOptions::new(FormatKind::ExtXyz))
        .unwrap()
        .wait()
        .unwrap_err();
    assert!(!err.is_cancelled());
    assert_eq!(fs::read(&out).unwrap(), b"SENTINEL_ORIGINAL");
    assert_eq!(count_tmp_files(dir.path()), 0);

    // Also test a semantic body error in a LATER frame so open() succeeds and valid
    // earlier frames are actually emitted into the pipeline before read_frame() fails (H1).
    let body_bad = dir.path().join("body_bad.extxyz");
    let content = concat!(
        "1\nProperties=species:S:1:pos:R:3 energy=-1.0\n",
        "C 0.0 0.0 0.0\n",
        "1\nProperties=species:S:1:pos:R:3 energy=-2.0\n",
        "C 0.5 0.0 0.0\n",
        "1\nProperties=species:S:1:pos:R:3 energy=-3.0\n",
        "C NOT_A_FLOAT 0.0 0.0\n",
    );
    fs::write(&body_bad, content).unwrap();
    // Explicitly verify scan succeeds with 3 frames and only frame 2 fails during read_frame().
    let pre_reader = ExtXyzReader::open(&body_bad, None).unwrap();
    assert_eq!(pre_reader.len(), 3);
    assert!(pre_reader.read_frame(0).is_ok());
    assert!(pre_reader.read_frame(1).is_ok());
    assert!(matches!(
        pre_reader.read_frame(2),
        Err(StrucioError::Parse { .. })
    ));

    let err2 = ExportJob::from_file(&body_bad, &out, ExportOptions::new(FormatKind::ExtXyz))
        .unwrap()
        .wait()
        .unwrap_err();
    assert!(!err2.is_cancelled());
    assert!(
        matches!(err2, StrucioError::Parse { .. }),
        "expected Parse error from frame 2, got {err2:?}"
    );
    assert_eq!(fs::read(&out).unwrap(), b"SENTINEL_ORIGINAL");
    assert_eq!(count_tmp_files(dir.path()), 0);
}

#[test]
fn compressed_input_and_non_atomic_aliasing_are_rejected() {
    let dir = tempdir().unwrap();
    let gz_in = dir.path().join("input.extxyz.gz");
    fs::write(&gz_in, b"fake gz").unwrap();
    let out = dir.path().join("out.extxyz");
    let err = ExportJob::from_file(&gz_in, &out, ExportOptions::new(FormatKind::ExtXyz))
        .unwrap_err();
    assert!(matches!(err, StrucioError::UnsupportedFormat { .. }));

    // Non-atomic in-place aliasing must fail before truncating the source.
    let plain_in = dir.path().join("same.extxyz");
    let frames = vec![make_frame(0)];
    export_frames_sync(&frames, &plain_in, &ExportOptions::new(FormatKind::ExtXyz), None).unwrap();
    let original = fs::read(&plain_in).unwrap();

    let mut non_atomic = ExportOptions::new(FormatKind::ExtXyz);
    non_atomic.atomic = false;
    let alias_err = ExportJob::from_file(&plain_in, &plain_in, non_atomic).unwrap_err();
    assert!(matches!(alias_err, StrucioError::InvalidData(_)));
    assert_eq!(fs::read(&plain_in).unwrap(), original);
}

#[test]
fn cancel_exits_promptly_and_cleans_tmp_within_100ms() {
    let dir = tempdir().unwrap();
    let out = dir.path().join("cancelled.extxyz");
    let frames: Vec<Frame> = (0..5_000).map(make_frame).collect();

    let mut opts = ExportOptions::new(FormatKind::ExtXyz);
    opts.workers = 2;
    opts.atomic = true;

    let job = ExportJob::from_frames(frames, &out, opts).unwrap();
    let t0 = Instant::now();
    job.cancel();
    let err = job.wait().unwrap_err();
    let dt = t0.elapsed();
    assert!(err.is_cancelled());
    assert!(dt < Duration::from_millis(100), "cancel took {dt:?}");
    assert!(!out.exists());
    assert_eq!(count_tmp_files(dir.path()), 0);
}

#[test]
fn idle_async_writer_cancel_cleans_tmp_while_handle_alive() {
    let dir = tempdir().unwrap();
    let out = dir.path().join("idle_cancel.extxyz");
    let opts = ExportOptions::new(FormatKind::ExtXyz);
    let writer = AsyncWriter::create(&out, opts, BackpressurePolicy::Block).unwrap();
    writer.push(make_frame(0)).unwrap();
    thread::sleep(Duration::from_millis(20));

    let t0 = Instant::now();
    writer.cancel();
    let deadline = t0 + Duration::from_millis(250);
    loop {
        let p = writer.progress();
        if p.state == JobState::Cancelled && count_tmp_files(dir.path()) == 0 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "idle writer did not transition to Cancelled and remove .tmp: state={:?}, tmp={}",
            p.state,
            count_tmp_files(dir.path())
        );
        thread::sleep(Duration::from_millis(5));
    }
    let err = writer.finish().unwrap_err();
    assert!(err.is_cancelled());
    assert!(!out.exists());
}

#[test]
fn async_writer_preserves_first_error_across_concurrent_pushes() {
    let dir = tempdir().unwrap();
    let bad_out = dir.path().join("nonexistent_dir").join("out.extxyz");
    let writer = Arc::new(
        AsyncWriter::create(
            &bad_out,
            ExportOptions::new(FormatKind::ExtXyz),
            BackpressurePolicy::Block,
        )
        .unwrap(),
    );
    thread::sleep(Duration::from_millis(30));

    let mut handles = Vec::new();
    for i in 0..8 {
        let w = Arc::clone(&writer);
        handles.push(thread::spawn(move || {
            let res = w.push(make_frame(i));
            assert!(matches!(res, Err(PushError::Failed(_))), "got {res:?}");
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let writer = Arc::try_unwrap(writer).unwrap();
    let err = writer.finish().unwrap_err();
    assert!(
        matches!(err, StrucioError::Io { .. }),
        "expected original Io error, got {err:?}"
    );
}

#[test]
fn async_writer_concurrent_push_filter_and_completed_state() {
    let dir = tempdir().unwrap();
    let out = dir.path().join("stream.extxyz");

    let mut opts = ExportOptions::new(FormatKind::ExtXyz);
    opts.workers = 2;
    opts.max_inflight_bytes = 64 * 1024;
    opts.energy_max = Some(-5.0);

    let writer = Arc::new(
        AsyncWriter::create(
            &out,
            opts,
            BackpressurePolicy::WaitTimeout(Duration::from_millis(50)),
        )
        .unwrap(),
    );

    let mut handles = Vec::new();
    for t in 0..4 {
        let w = Arc::clone(&writer);
        handles.push(thread::spawn(move || {
            for k in 0..10 {
                let idx = t * 10 + k;
                loop {
                    match w.push(make_frame(idx)) {
                        Ok(()) => break,
                        Err(PushError::Full | PushError::Timeout) => {
                            thread::sleep(Duration::from_millis(2));
                        }
                        Err(e) => panic!("unexpected push error: {e}"),
                    }
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let writer = Arc::try_unwrap(writer).unwrap();
    let res = writer.finish().unwrap();
    // Frames 0..=4 have energy 0..-4 (> -5.0), so 35 frames pass filter.
    assert_eq!(res.frames_written, 35);
    assert_eq!(ExtXyzReader::open(&out, None).unwrap().len(), 35);

    // Verify observed Completed state and cancel-after-completion stays Ok.
    let out2 = dir.path().join("completed.extxyz");
    let job = ExportJob::from_frames(vec![make_frame(0)], &out2, ExportOptions::new(FormatKind::ExtXyz))
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    while job.progress().state != JobState::Completed {
        assert!(Instant::now() < deadline, "job did not reach Completed state");
        thread::sleep(Duration::from_millis(2));
    }
    job.cancel();
    let done = job.wait().unwrap();
    assert_eq!(done.frames_written, 1);

    // Verify WaitTimeout(ZERO) succeeds when idle capacity is available.
    let out3 = dir.path().join("zero_wait.extxyz");
    let w3 = AsyncWriter::create(
        &out3,
        ExportOptions::new(FormatKind::ExtXyz),
        BackpressurePolicy::WaitTimeout(Duration::ZERO),
    )
    .unwrap();
    w3.push(make_frame(0)).unwrap();
    assert_eq!(w3.finish().unwrap().frames_written, 1);
}

#[test]
fn poscar_and_traj_validation_errors() {
    let dir = tempdir().unwrap();

    // Compressed ASE .traj must be rejected upfront.
    let mut bad_traj = ExportOptions::new(FormatKind::AseTraj);
    bad_traj.compression = Compression::Gzip;
    let err = ExportJob::from_frames(vec![make_frame(0)], dir.path().join("a.traj.gz"), bad_traj)
        .unwrap_err();
    assert!(err.to_string().contains("compression"));

    // Selection on AsyncWriter must be rejected upfront.
    let mut bad_sel = ExportOptions::new(FormatKind::ExtXyz);
    bad_sel.selection = FrameSelection::Single(0);
    let sel_err = AsyncWriter::create(
        dir.path().join("sel.extxyz"),
        bad_sel,
        BackpressurePolicy::Block,
    );
    assert!(sel_err.is_err());

    // POSCAR with >1 frame must fail without committing output.
    let poscar_out = dir.path().join("POSCAR_bad");
    let err = ExportJob::from_frames(
        vec![make_frame(0), make_frame(1)],
        &poscar_out,
        ExportOptions::new(FormatKind::Poscar),
    )
    .unwrap()
    .wait()
    .unwrap_err();
    assert!(err.to_string().contains("POSCAR"));
    assert!(!poscar_out.exists());

    // POSCAR with 0 frames must fail without committing output.
    let poscar_empty = dir.path().join("POSCAR_empty");
    let err = ExportJob::from_frames(Vec::new(), &poscar_empty, ExportOptions::new(FormatKind::Poscar))
        .unwrap()
        .wait()
        .unwrap_err();
    assert!(err.to_string().contains("POSCAR"));
    assert!(!poscar_empty.exists());
}
