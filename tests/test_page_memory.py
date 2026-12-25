"""F385: links are packed once, before the data workers start, and give the same windows."""
import numpy as np

from openstroke.data import Page, pack_edges, page_bytes, window_edges


def _page(n=400, links=3000, big_kind=False, seed=0):
    r = np.random.default_rng(seed)
    e = r.integers(0, n, (links, 2)).astype(np.int64)
    k = r.integers(1, 2000 if big_kind else 16, links).astype(np.int64)
    z = np.zeros(n, np.int64)
    return Page("p", "hvac", np.zeros((n, 47), np.float32), np.zeros((n, 2), np.float32), np.zeros((n, 16, 2), np.float16), z,
                np.zeros(n, np.uint8), np.ones(n, np.float32), z, edges=e, ekind=k)


def test_packed_links_give_the_same_windows_and_no_new_copies():
    for big in (False, True):
        a, b = _page(big_kind=big), _page(big_kind=big)
        before = page_bytes(b)
        pack_edges(b)
        assert page_bytes(b) == before - 3000 * (24 - (12 if big else 9))
        kept = b.edges
        for lo, hi in ((0, 400), (0, 150), (100, 330), (399, 400), (5, 5)):
            wa, wb = window_edges(a, lo, hi), window_edges(b, lo, hi)
            for key in ("edges", "ekind"):
                assert wa[key].dtype == wb[key].dtype
                np.testing.assert_array_equal(wa[key], wb[key])
        assert b.edges is kept and b._e_sorted is kept          # nothing a worker would keep for itself
        assert pack_edges(b).edges is kept


def test_pages_without_links():
    p = _page()
    p.edges, p.ekind = np.zeros((0, 2), np.int64), np.zeros(0, np.int64)
    assert window_edges(pack_edges(p), 0, 10)["edges"].dtype == np.int64
    p.edges = p.ekind = None
    assert window_edges(pack_edges(p), 0, 10) == {}


def test_free_ram_of_a_container_does_not_count_cached_files(monkeypatch):
    import builtins
    import io
    from types import SimpleNamespace

    from openstroke.engine import side_worker as sw

    g = 2**30
    files = {"/proc/meminfo": "MemTotal: 99 kB\nMemAvailable: 104857600 kB\n",       # the host: 100 GB
             "/sys/fs/cgroup/memory.max": str(31 * g), "/sys/fs/cgroup/memory.current": str(28 * g),
             "/sys/fs/cgroup/memory.stat": f"anon {17 * g}\ninactive_file {9 * g}\nactive_file {g}\n"}
    real = builtins.open
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: io.StringIO(files[f]) if f in files else real(f, *a, **k))
    monkeypatch.setattr(sw, "os", SimpleNamespace(name="posix"))
    assert sw.free_ram_gb() == 13.0
    files["/sys/fs/cgroup/memory.max"] = "max"
    assert sw.free_ram_gb() == 100.0
