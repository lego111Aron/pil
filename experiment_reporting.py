import csv
import json
import math
import sys
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots


METRIC_FIELDS = (
    "phase",
    "epoch",
    "train_loss",
    "train_accuracy_pct",
    "test_accuracy_pct",
    "epoch_seconds",
)

SUMMARY_FIELDS = (
    "dataset",
    "status",
    "model",
    "linear_pretraining_grad_clip",
    "num_classes",
    "train_samples",
    "test_samples",
    "image_shape",
    "pretraining_test_accuracy_pct",
    "clean_test_accuracy_pct",
    "unlearnable_test_accuracy_pct",
    "accuracy_drop_percentage_points",
    "data_load_seconds",
    "attack_generation_seconds",
    "total_seconds",
    "error",
)

PHASE_LABELS = {
    "linear_pretraining": "Linear pretraining",
    "clean_training": "Clean training",
    "unlearnable_training": "Unlearnable training",
}

PHASE_COLORS = {
    "linear_pretraining": "#2563eb",
    "clean_training": "#059669",
    "unlearnable_training": "#dc2626",
}


class TeeStream:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        if "\n" in text:
            self.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return self.streams[0].isatty()

    def fileno(self):
        return self.streams[0].fileno()

    def __getattr__(self, name):
        return getattr(self.streams[0], name)


@contextmanager
def tee_output(log_path):
    with Path(log_path).open("w", encoding="utf-8", buffering=1) as log_file:
        stdout = TeeStream(sys.stdout, log_file)
        stderr = TeeStream(sys.stderr, log_file)
        with redirect_stdout(stdout), redirect_stderr(stderr):
            yield


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            _json_safe(value),
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        file.write("\n")


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _format_metrics(metrics):
    formatted = []
    for row in metrics:
        formatted.append(
            _json_safe({
                "phase": row["phase"],
                "epoch": row["epoch"],
                "train_loss": row["train_loss"],
                "train_accuracy_pct": row["train_accuracy"] * 100,
                "test_accuracy_pct": row["test_accuracy"] * 100,
                "epoch_seconds": row["epoch_seconds"],
            })
        )
    return formatted


def _apply_plot_style(figure, title, width, height):
    figure.update_layout(
        title={
            "text": title,
            "x": 0.02,
            "xanchor": "left",
            "y": 0.99,
            "yanchor": "top",
        },
        template="plotly_white",
        width=width,
        height=height,
        autosize=False,
        font={"family": "Arial, sans-serif", "size": 13, "color": "#1f2937"},
        margin={"l": 75, "r": 35, "t": 155, "b": 85},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.08,
            "xanchor": "left",
            "x": 0,
        },
        hovermode="x unified",
    )


def _dataset_figure(dataset, metrics, summary):
    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.13,
        row_heights=[0.58, 0.42],
        subplot_titles=("Accuracy by epoch", "Training loss by epoch"),
    )

    for phase, label in PHASE_LABELS.items():
        phase_rows = [row for row in metrics if row["phase"] == phase]
        if not phase_rows:
            continue
        epochs = [row["epoch"] for row in phase_rows]
        color = PHASE_COLORS[phase]
        figure.add_trace(
            go.Scatter(
                x=epochs,
                y=[row["train_accuracy_pct"] for row in phase_rows],
                mode="lines+markers",
                name=f"{label} — train",
                legendgroup=phase,
                line={"color": color, "width": 2},
                marker={"size": 5},
            ),
            row=1,
            col=1,
        )
        figure.add_trace(
            go.Scatter(
                x=epochs,
                y=[row["test_accuracy_pct"] for row in phase_rows],
                mode="lines+markers",
                name=f"{label} — test",
                legendgroup=phase,
                line={"color": color, "width": 2, "dash": "dash"},
                marker={"size": 5},
            ),
            row=1,
            col=1,
        )
        figure.add_trace(
            go.Scatter(
                x=epochs,
                y=[row["train_loss"] for row in phase_rows],
                mode="lines+markers",
                name=label,
                legendgroup=phase,
                showlegend=False,
                line={"color": color, "width": 2},
                marker={"size": 5},
            ),
            row=2,
            col=1,
        )

    if not metrics:
        figure.add_annotation(
            text=summary.get("error") or "No training metrics were recorded.",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )

    _apply_plot_style(
        figure,
        f"{dataset} — training report",
        width=1180,
        height=760,
    )
    figure.update_yaxes(title_text="Accuracy (%)", range=[0, 100], row=1, col=1)
    figure.update_yaxes(title_text="Loss", rangemode="tozero", row=2, col=1)
    figure.update_xaxes(title_text="Epoch", row=2, col=1)
    return figure


def _comparison_figure(summaries):
    completed = [row for row in summaries if row.get("status") == "completed"]
    figure = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.12,
        subplot_titles=("Final test accuracy", "Clean-to-unlearnable drop"),
    )

    names = [row["dataset"] for row in completed]
    figure.add_trace(
        go.Bar(
            x=names,
            y=[row.get("clean_test_accuracy_pct") for row in completed],
            name="Clean",
            marker_color="#059669",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Bar(
            x=names,
            y=[row.get("unlearnable_test_accuracy_pct") for row in completed],
            name="Unlearnable",
            marker_color="#dc2626",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Bar(
            x=names,
            y=[row.get("accuracy_drop_percentage_points") for row in completed],
            name="Accuracy drop (pp)",
            marker_color="#7c3aed",
        ),
        row=1,
        col=2,
    )
    if not completed:
        figure.add_annotation(
            text="No completed dataset runs are available.",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )

    _apply_plot_style(
        figure,
        "Cross-dataset comparison",
        width=1280,
        height=640,
    )
    figure.update_layout(barmode="group")
    figure.update_yaxes(title_text="Accuracy (%)", range=[0, 100], row=1, col=1)
    figure.update_yaxes(
        title_text="Percentage points",
        zeroline=True,
        row=1,
        col=2,
    )
    figure.update_xaxes(tickangle=-35)
    return figure


def write_dataset_report(output_dir, config, metrics, summary):
    output_dir = Path(output_dir)
    formatted_metrics = _format_metrics(metrics)
    write_json(output_dir / "config.json", config)
    write_json(output_dir / "metrics.json", formatted_metrics)
    _write_csv(output_dir / "metrics.csv", formatted_metrics, METRIC_FIELDS)
    safe_summary = _json_safe(summary)
    _dataset_figure(
        safe_summary["dataset"], formatted_metrics, safe_summary
    ).write_html(
        output_dir / "metrics.html",
        include_plotlyjs=True,
        full_html=True,
    )
    write_json(output_dir / "summary.json", safe_summary)


def write_run_report(output_dir, summaries):
    output_dir = Path(output_dir)
    safe_summaries = _json_safe(summaries)
    write_json(output_dir / "summary.json", safe_summaries)
    _write_csv(output_dir / "summary.csv", safe_summaries, SUMMARY_FIELDS)
    _comparison_figure(safe_summaries).write_html(
        output_dir / "comparison.html",
        include_plotlyjs=True,
        full_html=True,
    )
