"""Site mapping and home-relative paths (`config.SiteConfig`, `load_site`, `PathsConfig`)."""

from pathlib import Path

import pytest
from dacite import Config, from_dict

from subliminal_learning.config import (
    PathsConfig,
    SiteConfig,
    load_site,
    resolve_queue_root,
)

A40_HOME = "/mnt/ssd-1/soar-subliminal/vishesh"


@pytest.fixture(autouse=True)
def _fresh_site_cache():
    load_site.cache_clear()
    yield
    load_site.cache_clear()


def _write(path: Path, text: str) -> str:
    path.write_text(text)
    return str(path)


def test_site_absent_section_is_identity(tmp_path):
    site = load_site(_write(tmp_path / "paths.yaml", "output_root: /x\n"))
    assert site == SiteConfig()
    assert site.path(f"{A40_HOME}/hlopt") == Path(f"{A40_HOME}/hlopt")


def test_site_path_uses_longest_matching_prefix(tmp_path):
    text = (
        "site:\n"
        "  roots:\n"
        f"    {A40_HOME}: {tmp_path}/ssd1\n"
        f"    {A40_HOME}/hlopt: {tmp_path}/hlopt\n"
    )
    site = load_site(_write(tmp_path / "paths.yaml", text))
    assert site.path(f"{A40_HOME}/hlopt/config") == tmp_path / "hlopt" / "config"
    assert site.path(f"{A40_HOME}/xopt/hard") == tmp_path / "ssd1" / "xopt" / "hard"
    assert site.path(f"{A40_HOME}2/x") == Path(f"{A40_HOME}2/x")
    assert site.path("/mnt/cold-1/soar-subliminal/vishesh/a") == Path(
        "/mnt/cold-1/soar-subliminal/vishesh/a"
    )


def test_site_expands_home_and_reads_nodes(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    text = (
        "site:\n"
        "  nodes: [tars, viki]\n"
        "  home_node: tars\n"
        "  lock_prefix: /dev/shm/anandvh-jobq\n"
        "  clone: ~/projects/repo\n"
        "  roots:\n"
        f"    {A40_HOME}: ~/data\n"
    )
    site = load_site(_write(tmp_path / "paths.yaml", text))
    assert site.nodes == ("tars", "viki")
    assert site.home_node == "tars"
    assert site.lock_prefix == "/dev/shm/anandvh-jobq"
    assert site.clone == tmp_path / "projects" / "repo"
    assert site.path(f"{A40_HOME}/x") == tmp_path / "data" / "x"


@pytest.mark.parametrize(
    "body",
    ["site:\n  nodez: [tars]\n", "site:\n  roots:\n    mnt/ssd-1: /data\n"],
)
def test_site_rejects_unknown_keys_and_relative_roots(tmp_path, body):
    with pytest.raises(ValueError):
        load_site(_write(tmp_path / "paths.yaml", body))


def test_site_explicit_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_site(str(tmp_path / "missing.yaml"))


def test_site_empty_env_means_no_site(tmp_path, monkeypatch):
    monkeypatch.setenv("SL_SITE_FILE", "")
    assert load_site() == SiteConfig()


def test_site_env_names_the_file(tmp_path, monkeypatch):
    text = f"site:\n  home_node: tars\n  roots:\n    {A40_HOME}: {tmp_path}\n"
    monkeypatch.setenv("SL_SITE_FILE", _write(tmp_path / "paths.yaml", text))
    assert load_site().home_node == "tars"


def test_paths_config_expands_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    data = {
        "output_root": "~/out",
        "hf_cache_root": "/abs/hf",
        "dataset_cache_root": "~/out/datasets",
        "wandb_dir": "~/out/wandb",
        "queue_root": "~/jobq/eleuther",
    }
    paths = from_dict(PathsConfig, data, config=Config(cast=[Path]))
    assert paths.output_root == tmp_path / "out"
    assert paths.hf_cache_root == Path("/abs/hf")
    assert paths.queue_root == tmp_path / "jobq" / "eleuther"
    assert paths.audit_root is None
    assert resolve_queue_root({"queue_root": "~/q"}) == tmp_path / "q"


def test_plan_modules_keep_a40_roots_without_site():
    from subliminal_learning.campaign import hlopt_plan, xfam2_plan

    assert hlopt_plan.CAMPAIGN_ROOT == Path(f"{A40_HOME}/hlopt")
    assert hlopt_plan.HOME_NODE == xfam2_plan.SOAR
    assert set(xfam2_plan.LOCK_PREFIX) == {
        xfam2_plan.SOAR,
        xfam2_plan.GONCALO,
        xfam2_plan.CLUSTER3,
        xfam2_plan.CLUSTER4,
        xfam2_plan.CLUSTER5,
    }
