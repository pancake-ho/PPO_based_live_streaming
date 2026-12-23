"""Four playback metrics per video and fixed sweep condition."""


def plot(rows, out):
    from matplotlib.figure import Figure

    metrics = {
        "avg_quality": "Played bitrate (Mbps)",
        "skip_rate": "Skipped fraction",
        "total_stall": "Cumulative stall (s)",
        "live_latency": "Live latency (s)",
    }
    vary_snr = len({r["snr_db"] for r in rows}) > 1
    x, fixed = ("snr_db", "buffer_s") if vary_snr else ("buffer_s", "snr_db")
    for index, (video, value) in enumerate(
        dict.fromkeys((r["dataset"], r[fixed]) for r in rows), 1
    ):
        fig = Figure(figsize=(10, 6), layout="constrained")
        fig.suptitle(f"{video} · {fixed} = {value:g}")
        group = [r for r in rows if r["dataset"] == video and r[fixed] == value]
        for ax, (key, label) in zip(fig.subplots(2, 2).flat, metrics.items()):
            for method in dict.fromkeys(r["method"] for r in group):
                points = sorted((r[x], r[key]) for r in group if r["method"] == method)
                ax.plot(*zip(*points), marker="o", label=method)
            ax.set(
                xlabel="Transmit SNR (dB)" if vary_snr else "Initial buffer (s)",
                ylabel=label,
            )
            ax.grid(alpha=0.2)
        fig.axes[0].legend(fontsize=8)
        fig.savefig(out / f"sweep_{index}.png", dpi=140)
