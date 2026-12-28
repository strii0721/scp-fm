"""Partition sparse KOLF measurement files without fetching other cell expression."""

import json
import time

import h5py
import numpy as np

from src.cli.pop_fm.kolf import (
    cache,
    digest,
    file_path,
    filename,
    indices,
    load,
    out,
    panels,
    read_selected,
)


def selected(data, start, mask):
    n = 200000
    a = [
        read_selected(data, start + i, mask[i : i + n]) for i in range(0, len(mask), n)
    ]
    return np.concatenate(a) if a else np.empty(0, dtype=data.dtype)


def build(panel, parts, record):
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    roles = indices(panel)
    metadata = np.load(out / panel / "panel.npz")
    columns = metadata["columns"]
    n = int(metadata["cell_count"])
    selected_rows = np.concatenate([roles[k] for k in parts])
    keep = np.zeros(n, bool)
    keep[selected_rows] = True
    assert keep.sum() == len(selected_rows)
    if "test" not in parts:
        assert not keep[roles["test"]].any()
    elif set(parts) != {"test"}:
        raise ValueError("Do not mix blind and development rows")
    order = np.full(n, -1, int)
    order[selected_rows] = np.arange(len(selected_rows))
    writers = {}
    for part in parts:
        key = file_path(panel, part)
        if key.exists():
            raise FileExistsError(key)
        writers[part] = np.lib.format.open_memmap(
            key, mode="w+", dtype=np.uint16, shape=(len(roles[part]), len(columns))
        )
    total = np.zeros(len(selected_rows), np.int64)
    starttime = time.perf_counter()
    max_count = 0
    with h5py.File(filename(panel), rdcc_nbytes=8 * 1024**2) as f:
        x = f["layers/counts"]
        ptr = x["indptr"][:]
        lookup = np.full(len(ptr) - 1, -1, int)
        lookup[columns] = np.arange(len(columns))
        # Group contiguous columns for HDF5 locality. Values are selected
        # from the file only for the requested rows.
        step = 96
        for begin in range(0, len(ptr) - 1, step):
            end = min(begin + step, len(ptr) - 1)
            start, stop = int(ptr[begin]), int(ptr[end])
            row = x["indices"][start:stop]
            mask = keep[row]
            if not mask.any():
                continue
            raw = selected(x["data"], start, mask)
            if not (
                np.isfinite(raw).all()
                and raw.min() >= 0
                and raw.max() < 65536
                and (np.rint(raw) == raw).all()
            ):
                raise ValueError("Invalid integer or out of range")
            max_count = max(max_count, int(raw.max()))
            r = order[row[mask]]
            total += np.bincount(r, weights=raw, minlength=len(total)).astype(np.int64)
            sel = lookup[begin:end]
            chosen = sel >= 0
            if chosen.any():
                col = np.repeat(np.arange(end - begin), np.diff(ptr[begin : end + 1]))[
                    mask
                ]
                take = chosen[col]
                # Accumulate possible duplicate coordinates before narrowing.
                buf = np.zeros((len(selected_rows), end - begin), np.uint32)
                np.add.at(buf, (r[take], col[take]), raw[take].astype(np.uint32))
                if buf.max() >= 65536:
                    raise ValueError("Summed count overflow")
                offset = 0
                for part, b in writers.items():
                    b[:, sel[chosen]] = buf[offset : offset + len(b), chosen]
                    offset += len(b)
            if (begin // step) % 40 == 0:
                print(
                    panel,
                    begin,
                    len(ptr) - 1,
                    round(time.perf_counter() - starttime, 1),
                )
        meta = {}
        for k in ["n_UMI_counts", "total_counts"]:
            z = f["obs/" + k]
            if not isinstance(z, h5py.Dataset):
                continue
            h = read_selected(z, 0, keep)
            observed = np.zeros_like(total, dtype=float)
            observed[order[keep]] = h
            meta[k] = [
                float(np.mean(total == observed)),
                float(abs(total - observed).max()),
            ]
        if meta and max(q[0] for q in meta.values()) < 0.999:
            print("Check native totals", meta)
    audit = dict(max_count=max_count, totals=meta, files={})
    offset = 0
    for part, b in writers.items():
        b.flush()
        y = load(panel, part)
        d = y.sum(1, dtype=np.int64)
        ref = total[offset : offset + len(b)]
        assert (d > 0).all() and (d <= ref).all()
        np.testing.assert_array_equal(y[::127], b[::127])
        offset += len(b)
        key = file_path(panel, part)
        audit["files"][part] = dict(
            shape=list(y.shape),
            minimum=int(d.min()),
            median=float(np.median(d)),
            excluded_fraction=1 - float(d.sum() / ref.sum()),
            bytes=key.stat().st_size,
            sha256=digest(key),
        )
    audit["seconds"] = time.perf_counter() - starttime
    record.write_text(json.dumps(audit, indent=2))
    print("ready", panel, audit)


def main():
    for panel in panels:
        build(
            panel, ["controls", "train", "validation"], out / panel / "development.json"
        )


if __name__ == "__main__":
    main()
