use assert_cmd::Command;
use predicates::prelude::*;
use tempfile::TempDir;

#[test]
fn test_cli_help() {
    let mut cmd = Command::cargo_bin("langlands").unwrap();
    cmd.arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("point-count"));
}

#[test]
fn test_cli_version() {
    let mut cmd = Command::cargo_bin("langlands").unwrap();
    cmd.arg("--version")
        .assert()
        .success()
        .stdout(predicate::str::contains(env!("CARGO_PKG_VERSION")));
}

#[test]
fn test_config_show() {
    let mut cmd = Command::cargo_bin("langlands").unwrap();
    let temp_dir = TempDir::new().unwrap();
    cmd.env("HOME", temp_dir.path()).arg("config").arg("show")
        .assert()
        .success();
}

#[test]
fn test_db_init() {
    let temp_dir = TempDir::new().unwrap();
    let db_path = temp_dir.path().join("test.db");
    
    let mut cmd = Command::cargo_bin("langlands").unwrap();
    cmd.env("HOME", temp_dir.path()).env("LANGLANDS_DB_PATH", db_path.to_str().unwrap())
        .arg("db").arg("init")
        .assert()
        .success();
}

#[test]
fn test_completions() {
    let mut cmd = Command::cargo_bin("langlands").unwrap();
    cmd.arg("completions").arg("bash")
        .assert()
        .success()
        .stdout(predicate::str::contains("langlands"));
}
#[test]
fn point_count_cli_reports_mismatch_and_rejects_bad_reduction() {
    let correct = Command::cargo_bin("langlands").unwrap()
        .args(["point-count", "5", "1", "1", "-3"]).output().unwrap();
    assert!(correct.status.success());
    let receipt: serde_json::Value = serde_json::from_slice(&correct.stdout).unwrap();
    assert_eq!(receipt["total_points"], 9);
    assert_eq!(receipt["matches"], true);

    let wrong = Command::cargo_bin("langlands").unwrap()
        .args(["point-count", "5", "1", "1", "-2"]).output().unwrap();
    assert_eq!(wrong.status.code(), Some(1));
    let receipt: serde_json::Value = serde_json::from_slice(&wrong.stdout).unwrap();
    assert_eq!(receipt["trace"], -3);
    assert_eq!(receipt["matches"], false);

    Command::cargo_bin("langlands").unwrap()
        .args(["point-count", "31", "1", "1"])
        .assert().code(2).stderr(predicate::str::contains("singular"));
}
