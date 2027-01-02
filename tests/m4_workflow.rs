use std::{env, fs, path::Path, process::Command};
use vktensor::{
    AdamW, Device, DeviceOptions, Optimizer, TrainingModel, checkpoint,
    dataset::{Column, Dataset, Partition, Schema, Split, Task},
    workflow::{
        Config, Mode, Predictor,
        adaptive::{self, Decision, StopReason},
    },
};

fn hardware() -> Device {
    Device::new(DeviceOptions {
        validation: env::var_os("VKTENSOR_VALIDATION").is_some(),
        ..DeviceOptions::default()
    })
    .unwrap()
}

fn schema(classification: bool) -> Schema {
    Schema {
        header: false,
        features: vec![Column::Index(0), Column::Index(1)],
        target: Column::Index(2),
        task: if classification {
            Task::Classification(vec!["0".into(), "1".into()])
        } else {
            Task::Regression
        },
    }
}

fn fixture(classification: bool) -> Dataset {
    Dataset::rows(
        (0..21)
            .map(|i| vec![i.to_string(), (i % 3).to_string(), (i % 2).to_string()])
            .collect(),
        schema(classification),
        Partition::Counts([13, 4, 4]),
    )
    .unwrap()
}

fn snapshot(dir: &Path) -> checkpoint::Checkpoint {
    checkpoint::load(dir.join("latest.vkt")).unwrap()
}

fn compare(a: &Path, b: &Path) {
    let a = snapshot(a);
    let b = snapshot(b);
    assert_eq!(a.state.updates, b.state.updates);
    assert_eq!(a.state.parameters, b.state.parameters);
    assert_eq!(a.state.first_moments, b.state.first_moments);
    assert_eq!(a.state.second_moments, b.state.second_moments);
    assert_eq!(a.best.epoch, b.best.epoch);
    assert_eq!(a.best.score, b.best.score);
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn adaptive_fit_pairs_validation_and_changes_rate_at_epoch_boundaries() {
    let device = hardware();
    for (mode, train_target) in [
        (Mode::Resident, 0),
        (
            Mode::Streaming {
                chunk: 7,
                shuffle: false,
            },
            1,
        ),
    ] {
        let dir = env::temp_dir().join(format!(
            "vktensor-adaptive-{}-{train_target}",
            std::process::id()
        ));
        // Zero normalized inputs leave only the output bias trainable here.
        let data = Dataset::rows(
            (0..51)
                .map(|i| {
                    let target = if i < 13 {
                        train_target
                    } else if i < 46 {
                        1
                    } else {
                        2
                    };
                    vec!["0".into(), "0".into(), target.to_string()]
                })
                .collect(),
            schema(false),
            Partition::Counts([13, 33, 5]),
        )
        .unwrap();
        let cfg = Config {
            optimizer: Optimizer::Sgd,
            mode,
            batch: 4,
            hidden: 5,
            epochs: 12,
            lr: 0.125,
            ..Config::default()
        };
        let mut rates = Vec::new();
        let report = adaptive::fit(
            &cfg,
            &device,
            &data,
            adaptive::Run::Start(&dir),
            train_target == 0,
            |row| {
                let epoch = row.training.epoch;
                assert_eq!(row.training.updates as u64, epoch * 4);
                assert_eq!(row.training.validation.rows, 33);
                assert_eq!(row.error_stats.rows(), 33);
                if let Some((gain, cutoff)) = row.paired_gain {
                    assert_eq!(gain.rows(), 33);
                    assert_eq!(cutoff, 0.);
                    if train_target == 0 {
                        assert_eq!(gain.mean().unwrap(), 0.);
                        assert_eq!(row.compared_epoch, Some(0));
                    } else {
                        assert!(gain.mean().unwrap() > 0.);
                        assert_eq!(row.compared_epoch, Some(epoch - 1));
                        assert_eq!(row.anchor_epoch, epoch);
                    }
                }
                rates.push(row.used_rate);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(rates[0], None);
        if train_target == 0 {
            assert_eq!(&rates[1..4], &[Some(0.125); 3]);
            assert_eq!(&rates[4..7], &[Some(0.0625); 3]);
            assert_eq!(&rates[7..], &[Some(0.03125); 3]);
            assert_eq!(report.last_epoch, 9);
            assert_eq!(report.stop, Some(StopReason::Plateau));
            assert_eq!(report.final_decision, Decision::Stop(StopReason::Plateau));
            assert_eq!(report.best_state.updates, 0);
            assert_eq!(report.best.error_limit.limit(), 1.);
            assert_eq!(report.test.unwrap().loss, 2.);
        } else {
            assert_eq!(&rates[1..], &[Some(0.125); 12]);
            assert_eq!(report.last_epoch, 12);
            assert_eq!(report.best_state.updates, 48);
            assert!(report.test.is_none());
        }
        if train_target == 0 {
            let stopped = adaptive::fit(
                &cfg,
                &device,
                &data,
                adaptive::Run::Resume(&dir),
                false,
                |_| panic!("a plateau stop must survive restart"),
            )
            .unwrap();
            assert_eq!(stopped.last_epoch, 9);
        }
        fs::remove_dir_all(&dir).unwrap();
    }
    assert_eq!(device.validation_errors(), 0);
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn adaptive_resume_replays_the_published_rate_cut_and_optimizer_state() {
    const RESTART: &str = "VKTENSOR_ADAPTIVE_RESTART";
    let device = hardware();
    let make_data = |last_target| {
        Dataset::rows(
            (0..51)
                .map(|i| {
                    vec![
                        "0".into(),
                        "0".into(),
                        if i < 13 {
                            "1"
                        } else if i < 46 {
                            "-1"
                        } else {
                            last_target
                        }
                        .into(),
                    ]
                })
                .collect(),
            schema(false),
            Partition::Counts([13, 33, 5]),
        )
        .unwrap()
    };
    let data = make_data("0");
    let cfg = Config {
        batch: 4,
        hidden: 5,
        epochs: 4,
        lr: 0.125,
        optimizer: Optimizer::AdamW(AdamW {
            decay: 0.,
            ..AdamW::default()
        }),
        mode: Mode::Streaming {
            chunk: 7,
            shuffle: true,
        },
        ..Config::default()
    };
    if let Some(dir) = env::var_os(RESTART) {
        let resumed = adaptive::fit(
            &cfg,
            &device,
            &data,
            adaptive::Run::Resume(Path::new(&dir)),
            false,
            |row| {
                assert_eq!(row.training.epoch, 4);
                assert_eq!(row.used_rate, Some(0.0625));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(resumed.last_epoch, 4);
        assert_eq!(resumed.best.error_limit.limit(), 1.);
        return;
    }
    let root = env::temp_dir().join(format!("vktensor-adaptive-resume-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let interrupted = root.join("interrupted");
    let continuous = root.join("continuous");
    adaptive::fit(
        &cfg,
        &device,
        &data,
        adaptive::Run::Start(&continuous),
        false,
        |_| Ok(()),
    )
    .unwrap();
    let result = adaptive::fit(
        &Config {
            epochs: 3,
            ..cfg.clone()
        },
        &device,
        &data,
        adaptive::Run::Start(&interrupted),
        false,
        |row| {
            if row.training.epoch == 3 {
                assert_eq!(row.decision, Decision::Continue { rate: 0.0625 });
                return Err(vktensor::Error::Data("interrupt after publication".into()));
            }
            Ok(())
        },
    );
    assert!(
        matches!(result, Err(vktensor::Error::Data(message)) if message == "interrupt after publication")
    );
    assert!(
        adaptive::fit(
            &cfg,
            &device,
            &make_data("1"),
            adaptive::Run::Resume(&interrupted),
            false,
            |_| panic!("mismatched data must fail before training")
        )
        .is_err()
    );
    assert!(
        Command::new(env::current_exe().unwrap())
            .args([
                "--include-ignored",
                "--exact",
                "adaptive_resume_replays_the_published_rate_cut_and_optimizer_state"
            ])
            .env(RESTART, &interrupted)
            .status()
            .unwrap()
            .success()
    );
    let state = |dir: &Path| checkpoint::load(dir.join("epoch-4.vkt")).unwrap().state;
    let (a, b) = (state(&interrupted), state(&continuous));
    assert_eq!((a.updates, b.updates), (16, 16));
    assert_eq!(a.parameters, b.parameters);
    assert!(a.first_moments.iter().any(|&moment| moment != 0.));
    assert_eq!(a.first_moments, b.first_moments);
    assert_eq!(a.second_moments, b.second_moments);
    fs::remove_dir_all(&root).unwrap();
    assert_eq!(device.validation_errors(), 0);
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn adaptive_extension_forks_best_screens_shards_and_resumes_with_global_steps() {
    let device = hardware();
    let parent_data = || {
        Dataset::rows(
            (0..51)
                .map(|i| {
                    vec![
                        "0".into(),
                        "0".into(),
                        if i < 13 { "1" } else { "0.5" }.into(),
                        i.to_string(),
                    ]
                })
                .collect(),
            schema(false),
            Partition::Counts([13, 33, 5]),
        )
        .unwrap()
    };
    let root = env::temp_dir().join(format!("vktensor-adaptive-extend-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let parent = root.join("parent");
    let shard_a = root.join("shard-a.csv");
    let shard_b = root.join("shard-b.csv");
    fs::write(&shard_a, "0,0,-100,51\n0,0,-100,52\n").unwrap();
    fs::write(&shard_b, "0,0,-100,53\n0,0,-100,54\n0,0,-100,55\n").unwrap();
    let shards = [shard_a, shard_b];
    let child_data = || {
        parent_data()
            .with_training_shards(&shards, Column::Index(3), None, 4096)
            .unwrap()
    };
    let parent_config = Config {
        batch: 4,
        hidden: 5,
        epochs: 2,
        lr: 0.125,
        ..Config::default()
    };
    let report = adaptive::fit(
        &parent_config,
        &device,
        &parent_data(),
        adaptive::Run::Start(&parent),
        false,
        |_| Ok(()),
    )
    .unwrap();
    assert_eq!(report.best_state.updates, 4);
    assert_eq!(report.last_epoch, 2);
    let parent_manifest = fs::read(parent.join("adaptive.manifest")).unwrap();
    for (i, mode) in [
        Mode::Resident,
        Mode::Streaming {
            chunk: 7,
            shuffle: false,
        },
    ]
    .into_iter()
    .enumerate()
    {
        let dir = root.join(format!("child-{i}"));
        let mut config = Config {
            mode,
            lr: report.best.next_rate,
            epochs: 1,
            ..parent_config.clone()
        };
        let data = child_data();
        let child = adaptive::fit(
            &config,
            &device,
            &data,
            adaptive::Run::Extend {
                dir: &dir,
                parent: &parent,
                parent_config: &parent_config,
            },
            false,
            |row| {
                assert_eq!(row.training.validation.rows, 33);
                match row.training.epoch {
                    0 => {
                        assert_eq!(row.training.updates, 4);
                        let screening = row.screening.unwrap();
                        assert_eq!((screening.rows, screening.flagged), (5, 5));
                    }
                    1 => assert_eq!(row.training.updates, 9),
                    _ => unreachable!(),
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(child.best.epoch, 0);
        assert_eq!(child.best_state.parameters, report.best_state.parameters);
        assert_eq!(
            child.best_state.first_moments,
            report.best_state.first_moments
        );
        assert_eq!(
            child.best_state.second_moments,
            report.best_state.second_moments
        );
        assert_eq!(child.lineage.unwrap().parent_epoch, 1);
        config.epochs = 3;
        let reordered = parent_data()
            .with_training_shards(
                &[shards[1].clone(), shards[0].clone()],
                Column::Index(3),
                None,
                4096,
            )
            .unwrap();
        assert!(
            adaptive::fit(
                &config,
                &device,
                &reordered,
                adaptive::Run::Resume(&dir),
                false,
                |_| { panic!("reordered shards must fail before training") }
            )
            .is_err()
        );
        let resumed = adaptive::fit(
            &Config {
                epochs: 2,
                ..config
            },
            &device,
            &child_data(),
            adaptive::Run::Resume(&dir),
            false,
            |row| {
                assert_eq!(row.training.epoch, 2);
                assert_eq!(row.training.updates, 14);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(resumed.lineage.unwrap().screening.flagged, 5);
    }
    assert_eq!(
        fs::read(parent.join("adaptive.manifest")).unwrap(),
        parent_manifest
    );
    fs::remove_dir_all(&root).unwrap();
    assert_eq!(device.validation_errors(), 0);
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn measured_pass_counts_updates_and_status_traffic() {
    let device = hardware();
    let data = fixture(false);
    for (mode, uploads) in [
        (Mode::Resident, 0),
        (
            Mode::Streaming {
                chunk: 4,
                shuffle: false,
            },
            8,
        ),
    ] {
        let cfg = Config {
            model: TrainingModel::Mlp,
            optimizer: Optimizer::Sgd,
            mode,
            batch: 4,
            hidden: 5,
            ..Config::default()
        };
        let row = cfg.measure(&device, &data, 2).unwrap();
        assert_eq!(row.updates, 4);
        assert_eq!(row.compute_submissions, 4);
        assert_eq!(row.transfer_submissions, uploads + 1);
        assert_eq!(row.host_waits, 4 + uploads + 1);
        assert_eq!(row.command_recordings, 4 + uploads + 1);
        assert_eq!(row.completion_polls, 0);
        // Seven dispatches per MLP/MSE/SGD update: four bindings and 88 push bytes each.
        assert_eq!(row.descriptor_writes, 4 * 7 * 4);
        assert_eq!(row.push_constant_bytes, 4 * 7 * 88);
        assert_eq!(row.upload_bytes, if uploads == 0 { 0 } else { 13 * 3 * 4 });
        assert_eq!(row.download_bytes, 8);
        assert_eq!(
            (row.allocations, row.pipeline_creations, row.idle_calls),
            (0, 0, 0)
        );
        assert!(row.host_wait_seconds <= row.train_seconds);
        assert!(row.status_seconds <= row.train_seconds);
    }
    assert_eq!(device.validation_errors(), 0);
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn streamed_restart_and_equivalence() {
    const ROOT: &str = "VKTENSOR_M4_RESTART";
    let child = env::var_os(ROOT);
    let root = child
        .as_ref()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| env::temp_dir().join(format!("vktensor-m4-{}", std::process::id())));
    if child.is_none() {
        fs::create_dir(&root).unwrap();
    }
    let device = hardware();
    for (i, model) in [
        TrainingModel::Mlp,
        TrainingModel::FixedRbf,
        TrainingModel::TrainableRbf,
    ]
    .into_iter()
    .enumerate()
    {
        for (j, optimizer) in [Optimizer::Sgd, Optimizer::AdamW(AdamW::default())]
            .into_iter()
            .enumerate()
        {
            for class in [false, true] {
                let data = fixture(class);
                let dir = root.join(format!("{i}-{j}-{class}"));
                let mut cfg = Config {
                    model,
                    optimizer,
                    batch: 4,
                    hidden: 5,
                    epochs: 10,
                    mode: Mode::Streaming {
                        chunk: 7,
                        shuffle: true,
                    },
                    ..Config::default()
                };
                let restart = dir.join("restart");
                if child.is_some() {
                    cfg.fit(&device, &data, &restart, true, true, |_| Ok(()))
                        .unwrap();
                    compare(&dir.join("direct"), &restart);
                    continue;
                }
                let report = cfg
                    .fit(&device, &data, &dir.join("direct"), false, true, |row| {
                        assert_eq!(u64::from(row.updates), 4 * row.epoch);
                        assert_eq!(row.validation.rows, 4);
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(report.test.unwrap().rows, 4);
                cfg.epochs = 4;
                cfg.fit(&device, &data, &restart, false, false, |_| Ok(()))
                    .unwrap();
                cfg.epochs = 5;
                cfg.mode = Mode::Streaming {
                    chunk: 8,
                    shuffle: true,
                };
                assert!(
                    cfg.fit(&device, &data, &restart, true, false, |_| Ok(()))
                        .is_err()
                );
                assert_eq!(snapshot(&restart).next_epoch, 5);
                cfg.epochs = 2;
                cfg.mode = Mode::Resident;
                let resident = dir.join("resident");
                cfg.fit(&device, &data, &resident, false, true, |_| Ok(()))
                    .unwrap();
                for chunk in [1, 3, 4, 5, 32] {
                    cfg.mode = Mode::Streaming {
                        chunk,
                        shuffle: false,
                    };
                    let streamed = dir.join(format!("chunk-{chunk}"));
                    cfg.fit(&device, &data, &streamed, false, true, |_| Ok(()))
                        .unwrap();
                    compare(&resident, &streamed);
                }
                let mut predictor = Predictor::load(&device, &restart.join("latest.vkt")).unwrap();
                let mut predictions = Vec::new();
                predictor
                    .predict(&[0., 0., 1., 1., 2., 2., 3., 0., 4., 1.], |row| {
                        if class {
                            assert!((row.iter().sum::<f32>() - 1.).abs() < 1e-6);
                        }
                        predictions.push(row.to_vec());
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(predictions.len(), 5);
            }
        }
    }
    if child.is_none() {
        let status = Command::new(env::current_exe().unwrap())
            .env(ROOT, &root)
            .args([
                "--exact",
                "streamed_restart_and_equivalence",
                "--include-ignored",
            ])
            .status()
            .unwrap();
        assert!(status.success());
        fs::remove_dir_all(root).unwrap();
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn bounded_csv_and_patience() {
    let device = hardware();
    let dir = env::temp_dir().join(format!("vktensor-m4-memory-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("input.csv");
    let mut cfg = Config {
        batch: 4,
        hidden: 4,
        epochs: 1,
        patience: Some(2),
        lr: f32::MIN_POSITIVE,
        mode: Mode::Streaming {
            chunk: 8,
            shuffle: true,
        },
        ..Config::default()
    };
    let mut capacity = None;
    for n in [80, 800] {
        fs::write(&path, "1,1,0\n".repeat(n + 8)).unwrap();
        let data = Dataset::csv(&path, schema(false), Partition::Counts([n, 4, 4])).unwrap();
        let mem = cfg.estimate(&device, &data).unwrap();
        if let Some(expected) = capacity {
            assert_eq!((mem.host, mem.device), expected);
        }

        capacity = Some((mem.host, mem.device));
        cfg.host_limit = mem.host - 1;
        assert!(cfg.estimate(&device, &data).is_err());
        cfg.host_limit = mem.host;
        cfg.device_limit = mem.device - 1;
        assert!(cfg.estimate(&device, &data).is_err());
        cfg.device_limit = mem.device;
        let measured = cfg.measure(&device, &data, 10).unwrap();
        assert_eq!(measured.updates as usize, n / cfg.batch);
        assert_eq!(measured.upload_bytes, (n * 3 * 4) as u64);
        assert_eq!(measured.allocations, 0);
        assert_eq!(measured.pipeline_creations, 0);
        assert_eq!(measured.idle_calls, 0);
        if let Some(seconds) = measured.gpu_seconds {
            assert!(seconds > 0.);
        }
        let run = dir.join(n.to_string());
        cfg.epochs = 1;
        cfg.fit(&device, &data, &run, false, false, |_| Ok(()))
            .unwrap();
        cfg.epochs = 5;
        let report = cfg
            .fit(&device, &data, &run, true, true, |_| Ok(()))
            .unwrap();
        assert_eq!((report.last_epoch, report.best_epoch), (2, 0));
        fs::write(&path, "2,1,0\n".repeat(n + 8)).unwrap();
        let changed = Dataset::csv(&path, schema(false), Partition::Counts([n, 4, 4])).unwrap();
        assert!(
            cfg.fit(&device, &changed, &run, true, false, |_| Ok(()))
                .is_err()
        );
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn mid_epoch_read_failure_leaves_latest_complete() {
    let device = hardware();
    let root = env::temp_dir().join(format!("vktensor-m4-failure-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let path = root.join("rows.csv");
    let rows = "1,2,0\n3,4,1\n".repeat(12);
    fs::write(&path, &rows).unwrap();
    let open = || Dataset::csv(&path, schema(true), Partition::Counts([16, 4, 4])).unwrap();
    let cfg = Config {
        batch: 4,
        hidden: 4,
        epochs: 3,
        mode: Mode::Streaming {
            chunk: 4,
            shuffle: false,
        },
        ..Config::default()
    };
    let run = root.join("restart");
    let result = cfg.fit(&device, &open(), &run, false, false, |row| {
        if row.epoch == 1 {
            fs::write(
                &path,
                format!("{}invalid,2,0\n", "1,2,0\n3,4,1\n".repeat(5)),
            )
            .unwrap();
        }

        Ok(())
    });
    assert!(result.is_err());
    assert_eq!(snapshot(&run).next_epoch, 2);
    fs::write(&path, rows).unwrap();
    let data = open();
    let report = cfg
        .fit(&device, &data, &run, true, true, |_| Ok(()))
        .unwrap();
    let best = run.join(format!("best-{}.vkt", report.best_epoch));
    let test = cfg.evaluate(&device, &data, &best, Split::Test).unwrap();
    assert_eq!(report.test.unwrap().loss, test.loss);
    let direct = root.join("direct");
    cfg.fit(&device, &data, &direct, false, false, |_| Ok(()))
        .unwrap();
    compare(&run, &direct);
    fs::remove_dir_all(root).unwrap();
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn clustered_rbf_matches_across_modes_and_checks_resume_settings() {
    let device = hardware();
    let root = env::temp_dir().join(format!("vktensor-rbf-init-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let data = fixture(true);
    let mut cfg = Config {
        model: TrainingModel::FixedRbf,
        hidden: 5,
        batch: 4,
        epochs: 1,
        rbf_width_scale: 0.25,
        rbf_kmeans: true,
        ..Config::default()
    };
    let resident = root.join("resident");
    let stream = root.join("stream");
    cfg.fit(&device, &data, &resident, false, false, |_| Ok(()))
        .unwrap();
    cfg.mode = Mode::Streaming {
        chunk: 3,
        shuffle: false,
    };
    cfg.fit(&device, &data, &stream, false, false, |_| Ok(()))
        .unwrap();
    compare(&resident, &stream);
    let saved = snapshot(&stream);
    assert!(saved.state.parameters[10..15].iter().all(|&x| x >= 0.1));
    cfg.rbf_width_scale = 0.5;
    cfg.epochs = 2;
    assert!(
        cfg.fit(&device, &data, &stream, true, false, |_| Ok(()))
            .is_err()
    );
    assert_eq!(snapshot(&stream).state.updates, saved.state.updates);
    fs::remove_dir_all(root).unwrap();
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn resident_replay_trains_through_the_workflow_and_matches_per_step_dispatch() {
    let device = hardware();
    let data = fixture(false);
    let root = env::temp_dir().join(format!("vktensor-m4-replay-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    // SGD through the GPU-resident replay path must be bit-identical to the
    // per-step dispatch path: same shader, batch order and learning rate, and
    // the replay run rebuilds the plan from device state losslessly each epoch.
    let base = Config {
        model: TrainingModel::Mlp,
        optimizer: Optimizer::Sgd,
        batch: 4,
        hidden: 5,
        epochs: 3,
        mode: Mode::Resident,
        ..Config::default()
    };
    let direct = root.join("direct");
    let report = base
        .fit(&device, &data, &direct, false, true, |row| {
            assert_eq!(u64::from(row.updates), 4 * row.epoch);
            assert_eq!(row.validation.rows, 4);
            Ok(())
        })
        .unwrap();
    assert_eq!(report.test.unwrap().rows, 4);
    let mut replay_cfg = base.clone();
    replay_cfg.resident_replay = true;
    let replay = root.join("replay");
    let replay_report = replay_cfg
        .fit(&device, &data, &replay, false, true, |row| {
            assert_eq!(u64::from(row.updates), 4 * row.epoch);
            Ok(())
        })
        .unwrap();
    assert_eq!(replay_report.test.unwrap().rows, 4);
    compare(&direct, &replay);
    // Resident replay needs the full dataset on the device, so it is rejected
    // outside `Mode::Resident` before any GPU work happens.
    let mut streaming = base;
    streaming.resident_replay = true;
    streaming.mode = Mode::Streaming {
        chunk: 4,
        shuffle: false,
    };
    assert!(
        streaming
            .fit(&device, &data, &root.join("stream"), false, false, |_| Ok(
                ()
            ))
            .is_err()
    );
    fs::remove_dir_all(root).unwrap();
    assert_eq!(device.validation_errors(), 0);
}
