use std::fs;
use std::process::Command;

use strucio_wire::{StreamRecord, decode_cwb1, decode_cws_stream};

fn strucio_bin() -> &'static str {
    env!("CARGO_BIN_EXE_strucio")
}

fn write_sample_extxyz(dir: &tempfile::TempDir) -> std::path::PathBuf {
    let p = dir.path().join("sample.extxyz");
    let data = concat!(
        "2\nLattice=\"10 0 0 0 10 0 0 0 10\" Properties=species:S:1:pos:R:3:forces:R:3 energy=-1.5 pbc=\"T T T\"\n",
        "C 0.0 0.0 0.0 0.3 0.4 0.0\n",
        "O 0.0 0.0 1.2 0.0 0.0 0.1\n",
        "2\nLattice=\"10 0 0 0 10 0 0 0 10\" Properties=species:S:1:pos:R:3:forces:R:3 energy=-2.0 pbc=\"T T T\"\n",
        "C 0.0 0.0 0.01 0.1 0.0 0.0\n",
        "O 0.0 0.0 1.21 0.0 0.0 0.05\n",
        "2\nLattice=\"10 0 0 0 10 0 0 0 10\" Properties=species:S:1:pos:R:3:forces:R:3 energy=-2.5 pbc=\"T T T\"\n",
        "C 0.0 0.0 0.02 0.0 0.0 0.0\n",
        "O 0.0 0.0 1.22 0.0 0.0 0.02\n",
    );
    fs::write(&p, data).unwrap();
    p
}

#[test]
fn cli_info_energies_convert_slice_and_dump_wire() {
    let dir = tempfile::tempdir().unwrap();
    let input = write_sample_extxyz(&dir);

    // info --json
    let out = Command::new(strucio_bin())
        .args(["info", input.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let info: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(info["format"], "extxyz");
    assert_eq!(info["n_frames"], 3);
    assert_eq!(info["n_atoms"], 2);
    assert_eq!(info["scan_completed"], true);

    // energies --json
    let out = Command::new(strucio_bin())
        .args(["energies", input.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let es: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(es.as_array().unwrap().len(), 3);
    assert_eq!(es[0]["energy"], -1.5);
    assert!((es[0]["fmax"].as_f64().unwrap() - 0.5).abs() < 1e-12);

    // convert -> .traj with filter
    let traj_out = dir.path().join("filtered.traj");
    let out = Command::new(strucio_bin())
        .args([
            "convert",
            input.to_str().unwrap(),
            traj_out.to_str().unwrap(),
            "--energy-max",
            "-1.9",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let conv: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(conv["frames_written"], 2);

    // slice -> .extxyz.zst
    let slice_out = dir.path().join("sliced.extxyz.zst");
    let out = Command::new(strucio_bin())
        .args([
            "slice",
            traj_out.to_str().unwrap(),
            slice_out.to_str().unwrap(),
            "--frames",
            "-1",
            "--format",
            "extxyz",
            "--compress",
            "zstd",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let sl: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(sl["frames_written"], 1);
    assert!(fs::metadata(&slice_out).unwrap().len() > 0);

    // dump-wire CWB1 qdelta16
    let cwb_out = dir.path().join("wire.cwb1");
    let out = Command::new(strucio_bin())
        .args([
            "dump-wire",
            input.to_str().unwrap(),
            cwb_out.to_str().unwrap(),
            "--codec",
            "qdelta16",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let decoded = decode_cwb1(&fs::read(&cwb_out).unwrap()).unwrap();
    assert_eq!(decoded.header.count, 3);
    assert_eq!(
        decoded.header.positions_encoding.as_deref(),
        Some("qdelta16-split-v1")
    );

    // dump-wire CWS1 streaming
    let cws_out = dir.path().join("wire.cws1");
    let out = Command::new(strucio_bin())
        .args([
            "dump-wire",
            input.to_str().unwrap(),
            cws_out.to_str().unwrap(),
            "--codec",
            "qdelta16",
            "--stream",
            "--chunk-size",
            "2",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let recs = decode_cws_stream(&fs::read(&cws_out).unwrap()).unwrap();
    assert_eq!(recs.len(), 3); // 2 chunks + 1 done
    assert!(matches!(recs[0], StreamRecord::Chunk(_)));
    assert!(matches!(recs[1], StreamRecord::Chunk(_)));
    assert!(matches!(recs[2], StreamRecord::Done(_)));

    // Verify chunk absolute start indices for sparse/non-zero selection.
    let sparse_cws = dir.path().join("sparse.cws1");
    let out = Command::new(strucio_bin())
        .args([
            "dump-wire",
            input.to_str().unwrap(),
            sparse_cws.to_str().unwrap(),
            "--select",
            "2,0",
            "--stream",
            "--chunk-size",
            "1",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let srecs = decode_cws_stream(&fs::read(&sparse_cws).unwrap()).unwrap();
    assert_eq!(srecs.len(), 3);
    match &srecs[0] {
        StreamRecord::Chunk(p) => {
            let d = decode_cwb1(p).unwrap();
            assert_eq!(d.header.start, 2);
            assert_eq!(d.frame_indices, Some(vec![2]));
        }
        _ => panic!("expected chunk 0"),
    }
    match &srecs[1] {
        StreamRecord::Chunk(p) => {
            let d = decode_cwb1(p).unwrap();
            assert_eq!(d.header.start, 0);
            assert_eq!(d.frame_indices, Some(vec![0]));
        }
        _ => panic!("expected chunk 1"),
    }

    // Negative zstd level accepted by CLI.
    let neg_zst = dir.path().join("neg.extxyz.zst");
    let out = Command::new(strucio_bin())
        .args([
            "slice",
            input.to_str().unwrap(),
            neg_zst.to_str().unwrap(),
            "--frames",
            "0:2",
            "--format",
            "extxyz",
            "--compress",
            "zstd",
            "--zstd-level",
            "-1",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(fs::metadata(&neg_zst).unwrap().len() > 0);

    // Atomic dump-wire preserves existing sentinel file when encoding fails (mixed topology).
    let mixed = dir.path().join("mixed.extxyz");
    fs::write(
        &mixed,
        concat!(
            "1\nProperties=species:S:1:pos:R:3\nC 0 0 0\n",
            "2\nProperties=species:S:1:pos:R:3\nC 0 0 0\nO 0 0 1\n",
        ),
    )
    .unwrap();
    let sentinel = dir.path().join("keep.cwb1");
    fs::write(&sentinel, b"SENTINEL").unwrap();
    let out = Command::new(strucio_bin())
        .args([
            "dump-wire",
            mixed.to_str().unwrap(),
            sentinel.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert_eq!(fs::read(&sentinel).unwrap(), b"SENTINEL");
}
