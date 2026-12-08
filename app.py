"""SSI saved-checkpoint inference with Google Drive HDF5 and upload alternatives."""
import json
import io
import re
import base64
from copy import deepcopy
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import tempfile
from pathlib import Path

import h5py
import streamlit as st
import streamlit.components.v1 as components
from google.auth.transport.requests import AuthorizedSession
from google.oauth2 import service_account
from inference_ensemble import available_models, predict_folds, prepare_model_bundle

# Short labels used only in user-facing plots and headings.  Internal model
# IDs remain unchanged so checkpoint lookup and CSV filtering are unaffected.
MODEL_DISPLAY_NAMES = {
    "mlp": "MLP",
    "tcn_lstm": "TCN-LSTM",
    "gnn_tcn": "GNN-TCN",
    "meshgraphnet": "MG",
    "graph_transformer": "GT",
    "graph_operator": "GO",
    "hybrid_mlp_meshgraphnet": "MLP-MG",
    "hybrid_mlp_graph_transformer": "MLP-GT",
    "hybrid_tcn_lstm_meshgraphnet": "TCN-LSTM-MG",
    "hybrid_tcn_lstm_graph_transformer": "TCN-LSTM-GT",
    "hybrid_gnn_tcn_graph_operator": "GNN-TCN-GO",
    "gpr": "GPR",
    "hybrid_mlp_gpr_predlevel": "MLP-GPR",
    "hybrid_meshgraphnet_gpr_predlevel": "MG-GPR",
    "hybrid_tcn_lstm_meshgraphnet_gpr_predlevel": "TCN-LSTM-MG-GPR",
}


def display_model_name(name):
    """Return the concise label for a model while preserving unknown names."""
    return MODEL_DISPLAY_NAMES.get(str(name), str(name))


_MODEL_LABEL_ALIASES = {
    **MODEL_DISPLAY_NAMES,
    "MeshGraphNet": "MG",
    "Graph Transformer": "GT",
    "Graph Operator": "GO",
    "Gaussian Process Regression (GPR)": "GPR",
    "Gaussian Process Regression": "GPR",
}
_MODEL_LABEL_LOOKUP = {name.casefold(): label
                       for name, label in _MODEL_LABEL_ALIASES.items()}
_MODEL_LABEL_PATTERN = re.compile(
    r"(?<![\w])(?:" + "|".join(
        re.escape(name) for name in sorted(_MODEL_LABEL_ALIASES, key=len, reverse=True)
    ) + r")(?![\w])", re.IGNORECASE)


def display_model_text(value):
    """Abbreviate model tokens in captions, series, baseline labels and hover text."""
    if not isinstance(value, str):
        return value
    value = re.sub(r"\\bactual\\b", lambda match: "Simulation" if match.group()[0].isupper() else "simulation", value, flags=re.IGNORECASE)
    return _MODEL_LABEL_PATTERN.sub(
        lambda match: _MODEL_LABEL_LOOKUP[match.group().casefold()], value)


def display_series_name(series):
    """Format composite model / fold / dataset labels for display."""
    return display_model_text(str(series))


def display_model_columns(frame):
    """Copy a table and abbreviate all user-facing model-name columns."""
    result = frame.copy() if isinstance(frame, pd.DataFrame) else pd.DataFrame(frame)
    for column in result.columns:
        if (pd.api.types.is_object_dtype(result[column].dtype)
                or pd.api.types.is_string_dtype(result[column].dtype)
                or isinstance(result[column].dtype, pd.CategoricalDtype)):
            result[column] = result[column].map(display_model_text)
    result = result.rename(index=display_model_text, columns=display_model_text)
    return result


def _format_display_number(value):
    """Use at most three decimal places; retain small nonzero values in scientific notation."""
    if not np.isfinite(value):
        return "—"
    if 0 < abs(value) < 0.001:
        return f"{value:.3e}"
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _styled_display_frame(frame):
    display = display_model_columns(frame)
    float_cols = display.select_dtypes(include=["floating"]).columns
    return display.style.format({column: _format_display_number for column in float_cols}, na_rep="—")


def render_model_table(frame, **kwargs):
    """Format displayed values without changing calculations or CSV downloads."""
    return st.dataframe(_styled_display_frame(frame), **kwargs)


def render_model_static_table(frame, **kwargs):
    return st.table(_styled_display_frame(frame), **kwargs)


def model_table_csv(frame):
    """Download the same model labels and numerical values displayed in tables."""
    return display_model_columns(frame).to_csv(index=False).encode("utf-8")


def _display_text_values(value):
    if isinstance(value, str):
        return display_model_text(value)
    if isinstance(value, (list, tuple)):
        return [_display_text_values(item) for item in value]
    if isinstance(value, np.ndarray) and value.dtype.kind in "OUS":
        return np.array([_display_text_values(item) for item in value], dtype=object)
    return value


def abbreviate_plot_spec(figure_spec):
    """Format a copy of chart labels, preserving numeric data and plot styling."""
    spec = deepcopy(figure_spec)
    for trace in spec.get("data", []):
        for field in ("name", "text", "hovertext", "hovertemplate", "customdata"):
            if field in trace and trace[field] is not None:
                trace[field] = _display_text_values(trace[field])
        if trace.get("legendgrouptitle", {}).get("text"):
            trace["legendgrouptitle"]["text"] = display_model_text(
                trace["legendgrouptitle"]["text"])
    layout = spec.get("layout", {})
    title = layout.get("title")
    if isinstance(title, dict) and title.get("text"):
        title["text"] = display_model_text(title["text"])
    elif isinstance(title, str):
        layout["title"] = display_model_text(title)
    for annotation in layout.get("annotations", []):
        if "text" in annotation:
            annotation["text"] = display_model_text(annotation["text"])
    for key, value in layout.items():
        if re.fullmatch(r"[xy]axis\d*", key):
            if "ticktext" in value:
                value["ticktext"] = _display_text_values(value["ticktext"])
            title = value.get("title")
            if isinstance(title, dict) and title.get("text"):
                title["text"] = display_model_text(title["text"])
        elif re.fullmatch(r"legend\d*", key):
            title = value.get("title")
            if isinstance(title, dict) and title.get("text"):
                title["text"] = display_model_text(title["text"])
    return spec


def abbreviate_plot_labels(figure):
    return go.Figure(abbreviate_plot_spec(figure.to_plotly_json()))


PLOT_FONT_FAMILIES = {
    "Courier New, Courier, monospace": "Courier New",
    "Liberation Mono, Courier New, monospace": "Liberation Mono",
    "Arial, sans-serif": "Arial",
    "Times New Roman, Times, serif": "Times New Roman",
    "Georgia, serif": "Georgia",
    "Verdana, sans-serif": "Verdana",
    "Tahoma, sans-serif": "Tahoma",
    "Trebuchet MS, sans-serif": "Trebuchet MS",
    "Helvetica, Arial, sans-serif": "Helvetica",
    "Calibri, Arial, sans-serif": "Calibri",
    "system-ui, sans-serif": "System font",
}
PLOT_FONT_ROLES = {
    "base": ("General plot text", 14),
    "title": ("Plot title", 20),
    "x_title": ("X-axis titles", 17),
    "y_title": ("Y-axis titles", 17),
    "x_ticks": ("X-axis ticks / radar spokes", 14),
    "y_ticks": ("Y-axis ticks / radar radial scale", 14),
    "legend": ("Legend entries / fold legend boxes", 13),
    "legend_title": ("Legend titles", 14),
    "annotation": ("Subplot titles / annotations", 17),
    "data_label": ("Data labels", 14),
    "hover": ("Hover text", 13),
    "colorbar_title": ("Color-scale titles", 17),
    "colorbar_ticks": ("Color-scale tick labels", 14),
}


def default_plot_font_settings():
    return {"family": next(iter(PLOT_FONT_FAMILIES)), "color": "#000000",
            "sizes": {role: size for role, (_, size) in PLOT_FONT_ROLES.items()},
            "families": {}, "colors": {}}


def _font_for_role(settings, role):
    return {"family": settings.get("families", {}).get(role) or settings["family"],
            "size": settings["sizes"][role],
            "color": settings.get("colors", {}).get(role) or settings["color"]}


def _set_font(target, field, settings, role):
    target.setdefault(field, {}).update(_font_for_role(settings, role))


def _title_spec(target):
    title = target.get("title")
    if not isinstance(title, dict):
        target["title"] = {"text": title} if isinstance(title, str) else {}
    return target["title"]


def apply_plot_font_spec(figure_spec, settings):
    """Apply fonts after chart-specific styling, including all subplot axes."""
    spec = deepcopy(figure_spec)
    if settings is None:
        return spec
    layout = spec.setdefault("layout", {})
    _set_font(layout, "font", settings, "base")
    _set_font(_title_spec(layout), "font", settings, "title")
    _set_font(layout.setdefault("hoverlabel", {}), "font", settings, "hover")

    def colorbar_fonts(bar):
        _set_font(bar, "tickfont", settings, "colorbar_ticks")
        _set_font(_title_spec(bar), "font", settings, "colorbar_title")

    for key, value in layout.items():
        if re.fullmatch(r"[xy]axis\d*", key):
            direction = key[0]
            _set_font(value, "tickfont", settings, direction + "_ticks")
            _set_font(_title_spec(value), "font", settings, direction + "_title")
        elif re.fullmatch(r"legend\d*", key):
            _set_font(value, "font", settings, "legend")
            _set_font(_title_spec(value), "font", settings, "legend_title")
        elif re.fullmatch(r"polar\d*", key):
            _set_font(value.setdefault("angularaxis", {}), "tickfont", settings, "x_ticks")
            _set_font(value.setdefault("radialaxis", {}), "tickfont", settings, "y_ticks")
        elif re.fullmatch(r"coloraxis\d*", key):
            colorbar_fonts(value.setdefault("colorbar", {}))
    for annotation in layout.get("annotations", []):
        is_legend = annotation.get("name") == "fold_dataset_legend"
        role = "legend" if is_legend else "annotation"
        _set_font(annotation, "font", settings, role)
        if is_legend:
            # Keep dataset marker colors while updating the legend's text color.
            annotation["text"] = annotation.get("text", "").replace(
                'style="color:#000000"',
                f'style="color:{_font_for_role(settings, role)["color"]}"')
    text_traces = {"scatter", "scattergl", "scatterpolar", "scatterpolargl",
                   "bar", "pie", "sunburst", "treemap", "funnel", "funnelarea"}
    for trace in spec.get("data", []):
        if trace.get("type", "scatter") in text_traces or "textfont" in trace:
            _set_font(trace, "textfont", settings, "data_label")
        _set_font(trace.setdefault("hoverlabel", {}), "font", settings, "hover")
        if "legendgrouptitle" in trace:
            _set_font(trace["legendgrouptitle"], "font", settings, "legend_title")
        for bar in (trace.get("colorbar"), trace.get("marker", {}).get("colorbar")):
            if isinstance(bar, dict):
                colorbar_fonts(bar)
    return spec


def apply_plot_label_spec(figure_spec, labels):
    """Change display labels without altering numerical values or axis limits."""
    spec = deepcopy(figure_spec)
    if labels is None:
        return spec
    layout = spec.setdefault("layout", {})
    if "title" in labels:
        _title_spec(layout)["text"] = display_model_text(labels["title"])
    for key, text in labels.get("axes", {}).items():
        if key in layout and re.fullmatch(r"[xy]axis\d*", key):
            _title_spec(layout[key])["text"] = display_model_text(text)
    for key, text in labels.get("legends", {}).items():
        if key in layout and re.fullmatch(r"legend\d*", key):
            _title_spec(layout[key])["text"] = display_model_text(text)
    spoke_labels = labels.get("spokes", {})
    if spoke_labels:
        for trace in spec.get("data", []):
            if trace.get("type") in {"scatterpolar", "scatterpolargl"} and "theta" in trace:
                trace["theta"] = [spoke_labels.get(str(value), value) for value in trace["theta"]]
        for key, value in layout.items():
            if re.fullmatch(r"polar\d*", key):
                angular = value.get("angularaxis", {})
                for field in ("categoryarray", "ticktext", "tickvals"):
                    if field in angular:
                        angular[field] = [spoke_labels.get(str(item), item) for item in angular[field]]
    return spec


def _initialize_plot_widget(key, value):
    if key not in st.session_state:
        st.session_state[key] = value


def _reset_plot_fonts(scope):
    for key in list(st.session_state):
        if key.startswith(f"plot_font_widget:{scope}:"):
            del st.session_state[key]
    st.session_state.pop(f"plot_font_saved:{scope}", None)


def plot_font_controls(scope, defaults=None):
    """Stable widget keys keep settings separate for each chart and the defaults."""
    saved_key = f"plot_font_saved:{scope}"
    seed = st.session_state.get(saved_key, defaults or default_plot_font_settings())
    prefix = f"plot_font_widget:{scope}:"
    st.button("Reset fonts", key=f"plot_font_reset:{scope}",
              on_click=_reset_plot_fonts, args=(scope,))
    _initialize_plot_widget(prefix + "family", seed["family"])
    _initialize_plot_widget(prefix + "color", seed["color"])
    family = st.selectbox("Shared font family", list(PLOT_FONT_FAMILIES),
                          format_func=PLOT_FONT_FAMILIES.get, key=prefix + "family")
    color = st.color_picker("Shared text color", key=prefix + "color")
    _initialize_plot_widget(prefix + "individual", bool(seed.get("families") or seed.get("colors")))
    individual = st.checkbox("Choose a separate font family and color for each element",
                             key=prefix + "individual")
    result = {"family": family, "color": color, "sizes": {}, "families": {}, "colors": {}}
    st.caption("Font sizes are in pixels. Radar spokes use X-tick settings; the radial scale uses Y-tick settings.")
    for role, (label, default_size) in PLOT_FONT_ROLES.items():
        cells = st.columns([3, 1.5, 2.5, 1.5] if individual else [3, 1.5])
        cells[0].write(label)
        _initialize_plot_widget(prefix + role + ":size", seed["sizes"].get(role, default_size))
        result["sizes"][role] = int(cells[1].number_input(
            f"{label} size (px)", min_value=6, max_value=96, step=1,
            key=prefix + role + ":size", label_visibility="collapsed"))
        if individual:
            _initialize_plot_widget(prefix + role + ":family", seed.get("families", {}).get(role, ""))
            result["families"][role] = cells[2].selectbox(
                f"{label} font", [""] + list(PLOT_FONT_FAMILIES),
                format_func=lambda font: PLOT_FONT_FAMILIES.get(font, "Use shared font"),
                key=prefix + role + ":family", label_visibility="collapsed")
            _initialize_plot_widget(prefix + role + ":color", seed.get("colors", {}).get(role) or color)
            result["colors"][role] = cells[3].color_picker(
                f"{label} color", key=prefix + role + ":color", label_visibility="collapsed")
    st.session_state[saved_key] = deepcopy(result)
    return result


def plot_label_controls(scope, spec):
    enabled_key = f"plot_labels_enabled:{scope}"
    saved_enabled_key = f"plot_labels_enabled_saved:{scope}"
    _initialize_plot_widget(enabled_key, st.session_state.get(saved_enabled_key, False))
    enabled = st.checkbox("Customize titles and axis labels", key=enabled_key)
    st.session_state[saved_enabled_key] = enabled
    if not enabled:
        return None
    layout = spec.get("layout", {})
    saved = st.session_state.get(f"plot_labels_saved:{scope}", {})
    def text_input(label, identity, original):
        key = f"plot_label_widget:{scope}:{identity}"
        _initialize_plot_widget(key, saved.get(identity, original or ""))
        value = st.text_input(label, key=key)
        saved[identity] = value
        return value
    result = {"title": text_input("Plot title", "title", _title_spec(layout).get("text", "")),
              "axes": {}, "legends": {}, "spokes": {}}
    axis_keys = sorted((key for key in layout if re.fullmatch(r"[xy]axis\d*", key)),
                       key=lambda key: (int(key[5:] or 1), key[0]))
    for key in axis_keys:
        number = int(key[5:] or 1)
        result["axes"][key] = text_input(
            f"{key[0].upper()}-axis label — panel {number}", key,
            _title_spec(layout[key]).get("text", ""))
    for key in layout:
        if re.fullmatch(r"legend\d*", key):
            result["legends"][key] = text_input(
                f"Legend title {key[6:]}", key, _title_spec(layout[key]).get("text", ""))
    spokes = list(dict.fromkeys(str(item) for trace in spec.get("data", [])
                               if trace.get("type") in {"scatterpolar", "scatterpolargl"}
                               for item in trace.get("theta", [])))
    for spoke in spokes:
        result["spokes"][spoke] = text_input(f"Radar label: {spoke}", f"spoke:{spoke}", spoke)
    if spokes and (any(not label.strip() for label in result["spokes"].values())
                   or len(set(result["spokes"].values())) != len(spokes)):
        st.warning("Give each radar spoke a different, nonempty label. Original spoke labels are used until corrected.")
        result["spokes"] = {}
    st.caption("Leave a title or axis label empty to hide it. Include units in your custom labels.")
    st.session_state[f"plot_labels_saved:{scope}"] = dict(saved)
    return result


def render_model_plot(figure, **kwargs):
    """Every chart receives the same font and label controls across all tabs."""
    scope = kwargs["key"]
    spec = abbreviate_plot_spec(figure.to_plotly_json())
    fonts = st.session_state.get("plot_fonts_active")
    with st.popover("Plot fonts and labels", use_container_width=True):
        labels_tab, fonts_tab = st.tabs(["Titles and axis labels", "Fonts"])
        with labels_tab:
            labels = plot_label_controls(scope, deepcopy(spec))
        with fonts_tab:
            override_key = f"plot_fonts_override:{scope}"
            saved_override_key = f"plot_fonts_override_saved:{scope}"
            _initialize_plot_widget(override_key, st.session_state.get(saved_override_key, False))
            override = st.checkbox("Use custom fonts for this plot", key=override_key)
            st.session_state[saved_override_key] = override
            if override:
                fonts = plot_font_controls(scope, st.session_state.get("plot_font_saved:all"))
            else:
                st.caption("Uses the shared plot-font settings at the top of the app, or the original style when those settings are off.")
    # Limit displayed numeric axes without rounding plot data.
    for key, axis in spec.get("layout", {}).items():
        if re.fullmatch(r"[xy]axis\d*", key) and axis.get("type") not in ("category", "date", "multicategory"):
            axis.setdefault("tickformat", ".3~f")
            axis.setdefault("exponentformat", "e")
            axis.setdefault("minexponent", 3)
    spec = apply_plot_label_spec(spec, labels)
    spec = apply_plot_font_spec(spec, fonts)
    return render_downloadable_plot(go.Figure(spec), **kwargs)


# One local component is shared by every plot. Plotly's installed JavaScript is
# served by Streamlit, so this needs neither a CDN nor another Python package.
# Figure data travels as component arguments, never as executable HTML.
_PLOT_DOWNLOAD_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
@font-face { font-family: 'Liberation Mono'; src: url('LiberationMono-Regular.ttf') format('truetype'); font-weight: 400; font-style: normal; }
@font-face { font-family: 'Liberation Mono'; src: url('LiberationMono-Bold.ttf') format('truetype'); font-weight: 700; font-style: normal; }
@font-face { font-family: 'Liberation Mono'; src: url('LiberationMono-Italic.ttf') format('truetype'); font-weight: 400; font-style: italic; }
@font-face { font-family: 'Liberation Mono'; src: url('LiberationMono-BoldItalic.ttf') format('truetype'); font-weight: 700; font-style: italic; }
body{margin:0;background:white;color:#222;font:13px Arial,sans-serif;overflow:hidden}
#toolbar{display:flex;align-items:center;gap:10px;min-height:36px;flex-wrap:wrap}
button{font:inherit;background:white;color:#222;border:1px solid #bbb;border-radius:4px;padding:6px 10px;cursor:pointer}
button:hover,button:focus-visible{background:#eee;outline:2px solid #1565c0;outline-offset:1px}
button:disabled{cursor:wait;opacity:.5}
#hint{color:#555;font-size:12px} #status{color:#b00020;white-space:pre-wrap}
#plot{width:100%} #menu{position:fixed;z-index:10000;padding:5px;background:white;border:1px solid #888;
box-shadow:0 3px 12px #0003;border-radius:5px;max-width:calc(100vw - 20px)}
#menu[hidden]{display:none} #menu button{display:block;width:100%;border:0;text-align:left;padding:9px}
#menu small{display:block;max-width:280px;padding:6px;color:#555;line-height:1.4}
</style></head><body>
<div id="toolbar"><button id="download" disabled aria-haspopup="menu" aria-expanded="false">Download data ▾</button>
<button id="expand" disabled>Expand plot</button><span id="hint">Right-click the plot to download its data.</span></div>
<div id="status" role="status" aria-live="polite"></div>
<div id="plot" tabindex="0" aria-label="Interactive plot; press Shift+F10 to download plotted data"></div>
<div id="menu" role="menu" hidden>
<button role="menuitem" data-export="plotted">Download plotted data (CSV)</button>
<button role="menuitem" data-export="inputs">Download trace inputs (CSV)</button>
<button role="menuitem" data-export="json">Download figure and data (JSON)</button>
<small>Exports all points in visible series. Hidden legend series are excluded; zoom does not filter rows.
Histogram CSVs contain rendered bins; trace inputs contain the original samples.</small>
</div>
<script src="plotly.min.js"></script><script>
"use strict";
const gd = document.getElementById("plot"), menu = document.getElementById("menu");
const downloadButton = document.getElementById("download"), expandButton = document.getElementById("expand");
const status = document.getElementById("status");
let chartKey = "plot", plotHeight = 500, expanded = false, rendered = false, revision = 0;
let renderQueue = Promise.resolve(), lastArgs = null;
const clone = value => JSON.parse(JSON.stringify(value, (key, item) =>
    ArrayBuffer.isView(item) ? Array.from(item) : item));
const array = value => Array.isArray(value) || ArrayBuffer.isView(value);
const at = (value, i) => array(value) ? value[i] : value;
const title = object => typeof object?.title === "string" ? object.title : object?.title?.text || "";
const axisKey = id => id[0] + "axis" + id.slice(1);
const isVisible = trace => trace.visible !== false && trace.visible !== "legendonly";
function send(type, data) { window.parent.postMessage({isStreamlitMessage:true, type, ...data}, "*"); }
function setHeight() {
    const height = expanded ? Math.max(plotHeight, 1000) : plotHeight;
    gd.style.height = height + "px";
    send("streamlit:setFrameHeight", {height: height + document.getElementById("toolbar").offsetHeight + status.offsetHeight + 8});
}
function baseRow(trace, index) {
    const xaxis = trace.xaxis || "x", yaxis = trace.yaxis || "y";
    return {chart:chartKey, plot_title:title(gd.layout), trace_index:index, series:trace.name || "",
        trace_type:trace.type || "scatter", legend_group:trace.legendgroup || "",
        xaxis, yaxis, x_label:title(gd.layout[axisKey(xaxis)]), y_label:title(gd.layout[axisKey(yaxis)]),
        polar_subplot:trace.subplot || "", trace_meta:trace.meta ?? ""};
}
function tickLabel(id, value) {
    const axis = gd.layout[axisKey(id)] || {}, values = axis.tickvals || [], labels = axis.ticktext || [];
    const index = Array.from(values).findIndex(v => v === value);
    return index >= 0 ? labels[index] : "";
}
function errorValues(error, value, i) {
    if (!error || error.visible === false) return null;
    const type = error.type || (error.array ? "data" : "percent");
    let plus, minus;
    if (type === "data") { plus = at(error.array, i); minus = error.symmetric === false ? at(error.arrayminus, i) : plus; }
    else if (type === "constant") { plus = error.value ?? 0; minus = error.symmetric === false ? (error.valueminus ?? 0) : plus; }
    else if (type === "percent") {
        plus = Math.abs(value) * (error.value ?? 10) / 100;
        minus = error.symmetric === false ? Math.abs(value) * (error.valueminus ?? 10) / 100 : plus;
    } else if (type === "sqrt") { plus = minus = Math.sqrt(Math.abs(value)); }
    return [plus, minus];
}
function traceRows(trace, index) {
    const coordinateFields = ["x", "y", "r", "theta", "z", "labels", "values"];
    const length = Math.max(0, ...coordinateFields.map(key => array(trace[key]) ? trace[key].length : 0));
    const rows = [], base = baseRow(trace, index);
    for (let i = 0; i < length; i++) {
        const row = {...base, row_kind:trace.type === "histogram" ? "histogram_sample" : "point", point_index:i};
        for (const key of coordinateFields) if (trace[key] !== undefined) row[key] = at(trace[key], i);
        // Plotly's implicit coordinates for ordinary scatter/bar traces.
        if (["scatter", "scattergl", "bar"].includes(trace.type || "scatter")) {
            if (trace.x === undefined) row.x = (trace.x0 ?? 0) + i * (trace.dx ?? 1);
            if (trace.y === undefined) row.y = (trace.y0 ?? 0) + i * (trace.dy ?? 1);
        }
        if (!coordinateFields.some(key => row[key] !== null && row[key] !== undefined)) continue;
        row.x_tick_label = tickLabel(base.xaxis, row.x);
        row.y_tick_label = tickLabel(base.yaxis, row.y);
        for (const key of ["text", "hovertext", "hovertemplate", "customdata", "ids"])
            if (trace[key] !== undefined) row[key] = at(trace[key], i);
        for (const axis of ["x", "y"]) {
            const errors = errorValues(trace["error_" + axis], row[axis], i);
            if (errors) {
                row[axis + "_error_plus"] = errors[0]; row[axis + "_error_minus"] = errors[1];
                if (typeof row[axis] === "number") {
                    row[axis + "_lower"] = Number.isFinite(errors[1]) ? row[axis] - errors[1] : null;
                    row[axis + "_upper"] = Number.isFinite(errors[0]) ? row[axis] + errors[0] : null;
                }
            }
        }
        rows.push(row);
    }
    return rows;
}
function histogramRows(trace, index) {
    // Read the same calculated bins Plotly draws, including normalization and
    // empty interior bins. Do not re-bin in Python with different edge rules.
    const calculated = gd.calcdata?.[index];
    const full = gd._fullData?.[index] || trace;
    const horizontal = full.orientation === "h", bins = full[horizontal ? "ybins" : "xbins"] || {};
    const width = Number(bins.size), base = baseRow(trace, index), rows = [];
    if (!Array.isArray(calculated)) throw new Error("Histogram bins are not ready. Wait for the plot and retry.");
    for (const point of calculated) {
        if (!Number.isFinite(point.p) || !Number.isFinite(point.s)) continue;
        const row = {...base, row_kind:"histogram_bin", point_index:rows.length,
            x:horizontal ? point.s : point.p, y:horizontal ? point.p : point.s,
            bin_center:point.p, bin_height:point.s, histnorm:full.histnorm || "count",
            histfunc:full.histfunc || "count", source_point_indices:point.pts || [],
            sample_count:point.pts?.length ?? null, hovertemplate:trace.hovertemplate || ""};
        if (Number.isFinite(width) && width > 0) {
            row.bin_left = point.p - width / 2; row.bin_right = point.p + width / 2;
        }
        rows.push(row);
    }
    if (!rows.length && (trace.x?.length || trace.y?.length))
        throw new Error("No rendered histogram bins are available. Use trace inputs or try again after rendering.");
    return rows;
}
function exportRows(inputs = false) {
    const rows = [];
    (gd.data || []).forEach((trace, index) => {
        if (!isVisible(trace)) return;
        const part = !inputs && trace.type === "histogram" ? histogramRows(trace, index) : traceRows(trace, index);
        for (const row of part) rows.push(row);
    });
    return rows;
}
function csvCell(value) {
    if (value === undefined || value === null || (typeof value === "number" && !Number.isFinite(value))) return "";
    let text = typeof value === "object" ? JSON.stringify(value) : String(value);
    // Keep numerical precision; protect text cells when opened in spreadsheets.
    if (typeof value === "string" && /^[\s]*[=+@-]/.test(text)) text = "'" + text;
    return /[",\r\n]/.test(text) ? '"' + text.replace(/"/g, '""') + '"' : text;
}
function rowsCSV(rows) {
    const keys = [...new Set(rows.flatMap(row => Object.keys(row)))];
    return "\ufeff" + [keys.map(csvCell).join(","), ...rows.map(row => keys.map(key => csvCell(row[key])).join(","))].join("\r\n");
}
function saveFile(contents, extension, mime, suffix) {
    const name = chartKey.replace(/[^A-Za-z0-9_.-]+/g, "_") || "plot";
    const url = URL.createObjectURL(new Blob([contents], {type:mime}));
    const link = document.createElement("a"); link.href = url; link.download = name + "_" + suffix + "." + extension;
    document.body.appendChild(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
}
function closeMenu() { menu.hidden = true; downloadButton.setAttribute("aria-expanded", "false"); }
function openMenu(x, y) {
    if (!rendered) return;
    menu.hidden = false; downloadButton.setAttribute("aria-expanded", "true");
    menu.style.left = Math.max(4, Math.min(x, window.innerWidth - menu.offsetWidth - 4)) + "px";
    menu.style.top = Math.max(4, Math.min(y, window.innerHeight - menu.offsetHeight - 4)) + "px";
    menu.querySelector("button").focus();
}
gd.addEventListener("contextmenu", event => { event.preventDefault(); openMenu(event.clientX, event.clientY); });
gd.addEventListener("keydown", event => {
    if ((event.shiftKey && event.key === "F10") || event.key === "ContextMenu") {
        event.preventDefault(); const rect = gd.getBoundingClientRect(); openMenu(rect.left + 12, rect.top + 12);
    }
});
downloadButton.addEventListener("click", () => {
    if (!menu.hidden) { closeMenu(); return; }
    const rect = downloadButton.getBoundingClientRect(); openMenu(rect.left, rect.bottom);
});
document.addEventListener("pointerdown", event => { if (!menu.contains(event.target) && event.target !== downloadButton) closeMenu(); });
document.addEventListener("keydown", event => {
    if (menu.hidden) return;
    const items = [...menu.querySelectorAll("button")], index = items.indexOf(document.activeElement);
    if (event.key === "Escape") { closeMenu(); downloadButton.focus(); }
    else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault(); items[(index + (event.key === "ArrowDown" ? 1 : items.length - 1)) % items.length].focus();
    }
});
window.addEventListener("blur", closeMenu);
menu.addEventListener("click", event => {
    const kind = event.target.closest("button")?.dataset.export; if (!kind) return;
    closeMenu(); status.textContent = "";
    try {
        if (kind === "json") {
            const data = gd.data.filter(isVisible);
            const payload = {format:"ssi-plot-data-v1", chart:chartKey, exported_at:new Date().toISOString(),
                scope:"All points in visible series; zoom does not filter rows",
                figure:clone({data, layout:gd.layout}), plotted_data:exportRows()};
            saveFile(JSON.stringify(payload, null, 2), "json", "application/json;charset=utf-8", "figure_data");
        } else {
            const rows = exportRows(kind === "inputs");
            if (!rows.length) throw new Error("No visible data to download. Show a series using the legend first.");
            saveFile(rowsCSV(rows), "csv", "text/csv;charset=utf-8", kind === "inputs" ? "trace_inputs" : "plotted_data");
        }
    } catch (error) { status.textContent = "Download failed: " + error.message; }
    setHeight();
});
expandButton.addEventListener("click", () => {
    expanded = !expanded; expandButton.textContent = expanded ? "Restore plot size" : "Expand plot";
    setHeight(); Plotly.relayout(gd, {height:expanded ? Math.max(plotHeight, 1000) : plotHeight});
});
new ResizeObserver(() => { if (rendered && gd.clientWidth > 0) { setHeight(); Plotly.Plots.resize(gd); } }).observe(document.getElementById("toolbar"));
window.addEventListener("message", event => {
    if (event.source !== window.parent || event.data?.type !== "streamlit:render") return;
    const args = event.data.args || {}, token = ++revision;
    downloadButton.disabled = true; expandButton.disabled = true; rendered = false; closeMenu();
    renderQueue = renderQueue.catch(() => {}).then(async () => {
        if (token !== revision) return;
        try {
            if (!window.Plotly) throw new Error("Plot library did not load. Reload the app.");
            // Ensure Plotly measures text using the bundled font, including styled text.
            if (document.fonts) {
                await Promise.all(["normal 400", "normal 700", "italic 400", "italic 700"].map(
                    style => document.fonts.load(style + ' 16px "Liberation Mono"')));
                await document.fonts.ready;
            }
            if (token !== revision) return;
            const spec = clone(args.figure); chartKey = args.chart_key || "plot";
            plotHeight = Number(spec.layout?.height) || 500;
            spec.layout = spec.layout || {}; spec.layout.autosize = true;
            if (args.use_container_width !== false) delete spec.layout.width;
            spec.layout.height = expanded ? Math.max(plotHeight, 1000) : plotHeight;
            setHeight();
            // Avoid resetting user zoom/legend state on unrelated Streamlit reruns.
            const signature = JSON.stringify(args);
            if (signature !== lastArgs) {
                await Plotly.react(gd, spec.data || [], spec.layout,
                    {responsive:true, displaylogo:false, ...args.config});
                lastArgs = signature;
            }
            if (token !== revision) return;
            status.textContent = ""; rendered = true;
            downloadButton.disabled = false; expandButton.disabled = false; setHeight();
        } catch (error) { status.textContent = "Could not render plot: " + error.message; setHeight(); }
    });
});
send("streamlit:componentReady", {apiVersion:1});
send("streamlit:setFrameHeight", {height:540});
</script></body></html>'''


@st.cache_resource(show_spinner=False)
def _plot_download_assets(component_html):
    """Write shared component assets once, using the installed Plotly version."""
    from plotly.offline import get_plotlyjs
    directory = Path(tempfile.mkdtemp(prefix="ssi_plot_download_"))
    (directory / "index.html").write_text(component_html, encoding="utf-8")
    (directory / "plotly.min.js").write_text(get_plotlyjs(), encoding="utf-8")
    from shutil import copyfile
    font_dir = Path(__file__).resolve().parent / "fonts"
    for style in ("Regular", "Bold", "Italic", "BoldItalic"):
        filename = f"LiberationMono-{style}.ttf"
        copyfile(font_dir / filename, directory / filename)
    return str(directory)


def _plain_plot_arrays(value):
    """Decode Plotly 6 binary arrays so CSV/JSON preserve numeric coordinates."""
    if isinstance(value, dict):
        if "bdata" in value and "dtype" in value:
            values = np.frombuffer(base64.b64decode(value["bdata"]), dtype=np.dtype(value["dtype"]))
            if value.get("shape"):
                shape = value["shape"]
                if isinstance(shape, str):
                    shape = tuple(int(part.strip()) for part in shape.split(","))
                values = values.reshape(shape)
            return values.tolist()
        return {key: _plain_plot_arrays(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _plain_plot_arrays(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_plain_plot_arrays(item) for item in value]
    return value


def render_downloadable_plot(figure, **kwargs):
    """Render the same figure with local, browser-side data downloads."""
    from plotly.utils import PlotlyJSONEncoder
    spec = json.loads(json.dumps(_plain_plot_arrays(figure.to_plotly_json()), cls=PlotlyJSONEncoder))
    component = components.declare_component("ssi_plot_download", path=_plot_download_assets(_PLOT_DOWNLOAD_HTML))
    return component(figure=spec, chart_key=str(kwargs["key"]),
                     use_container_width=kwargs.get("use_container_width", True),
                     config=kwargs.get("config", {}), key=f"plot_download:{kwargs['key']}", default=None)


def apply_reference_plot_style(fig):
    """Apply the common four-sided Cartesian style used in the reference plot."""
    axis = {
        "showline": True, "mirror": True, "linecolor": "#222222",
        "linewidth": 1.2, "showgrid": True, "gridcolor": "#C6C6C6",
        "griddash": "dash", "gridwidth": 1, "ticks": "outside",
        "ticklen": 5, "tickcolor": "#222222", "zeroline": False,
        "automargin": True,
    }
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    fig.update_layout(
        plot_bgcolor="white", paper_bgcolor="white",
        font={"family": "Courier New, Courier, monospace", "color": "#000000"},
        legend={
            "orientation": "v", "x": 0.02, "y": 0.98,
            "xanchor": "left", "yanchor": "top",
            "bgcolor": "rgba(255,255,255,0.92)",
            "bordercolor": "#222222", "borderwidth": 1,
            "font": {"family": "Courier New, Courier, monospace",
                     "size": 13, "color": "#000000"},
        },
    )
    return fig


st.set_page_config(page_title="SSI Bridge ML Ensemble V2.0", layout="wide")
st.title("SSI Bridge displacement prediction — Ensemble V2.0")
st.caption("15 model choices using the new cluster training export. V1.0 remains unchanged.")
with st.expander("Plot font settings — all tabs", expanded=False):
    st.caption("Set shared fonts here, or use 'Plot fonts and labels' above any chart for individual settings and editable axis labels.")
    if st.checkbox("Apply shared font settings to all plots", key="plot_fonts_all_enabled"):
        st.session_state["plot_fonts_active"] = plot_font_controls("all")
    else:
        st.session_state["plot_fonts_active"] = None
with st.expander("Model abbreviation key", expanded=True):
    st.table(pd.DataFrame(
        [(full_name, short_name) for full_name, short_name in MODEL_DISPLAY_NAMES.items()],
        columns=["Model", "Plot abbreviation"],
    ))

@st.cache_resource(show_spinner="Downloading and preparing the V2 model archive (first use only)...")
def load_v2_model_archive(file_id, credentials_json):
    return prepare_model_bundle(file_id, credentials_json)

try:
    credentials_json = st.secrets["google_service_account_json"]
    archive_file_id = st.secrets["google_drive"]["model_archive_file_id_V2"]
    root, BUNDLE_DATA_ROOT = load_v2_model_archive(archive_file_id, credentials_json)
    models = available_models(root)
except Exception as exc:
    st.error(f"Could not load V2 model archive. Check the Drive file ID, service-account access, and archive contents. Details: {type(exc).__name__}: {exc}")
    st.stop()

@st.cache_resource(show_spinner="Downloading the Google Drive HDF5 database (first use only)...")
def download_drive_database(file_id: str, credentials_json: str) -> str:
    """Download one restricted Drive file via service account; cache locally for app lifetime."""
    info = json.loads(credentials_json)
    credentials = service_account.Credentials.from_service_account_info(
        info, scopes=["https://www.googleapis.com/auth/drive.readonly"]
    )
    session = AuthorizedSession(credentials)
    url = f"https://www.googleapis.com/drive/v3/files/{file_id}"
    # Stream the binary payload to disk, rather than holding ~200 MB in memory.
    response = session.get(url, params={"alt": "media"}, stream=True, timeout=120)
    response.raise_for_status()
    dest = Path(tempfile.mkdtemp(prefix="ssi_drive_hdf5_")) / "input_features.h5"
    try:
        with dest.open("wb") as out:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    out.write(chunk)
        with h5py.File(dest, "r") as test:
            if not test.keys():
                raise ValueError("Downloaded HDF5 file has no top-level groups")
        return str(dest)
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    finally:
        response.close()

tab_predict, tab_compare, tab_range, tab_overfit, tab_case_study, tab_new_prediction, tab_about, tab_journal, tab_knowledge = st.tabs([
    "Predict a simulation",
    "Simulation vs. predicted — 15 models",
    "Displacement range metrics",
    "Overfitting analysis — train / validation / test",
    "Case study & SHAP analysis",
    "New SSI response prediction",
    "About",
    "Journal figure comparisons",
    "Knowledge graph",
])

with tab_predict:
    mode = st.radio("Prediction mode", ["5-fold ensemble", "Single fold", "Compare all models"], horizontal=True)
    model = None
    fold = None
    if mode != "Compare all models":
        model = st.selectbox("Model", sorted(models), format_func=display_model_name)
        if mode == "Single fold":
            fold = st.selectbox("Fold", [e["fold"] for e in models[model]])

    source = st.radio("Input source", ["Google Drive database", "Upload HDF5 file"], horizontal=True)
    st.info("Use only trusted checkpoint files. Your saved models remain on the server.")

    # Uploaded files are stored in a session-local temp directory to survive widget reruns.
    path = None
    if source == "Google Drive database":
        try:
            file_id = st.secrets["google_drive"]["file_id"]
            credentials_json = st.secrets["google_service_account_json"]
        except (KeyError, FileNotFoundError):
            st.error("Missing Google Drive credentials in Streamlit Secrets. Switch to Upload HDF5 file, or configure Secrets.")
            st.stop()
        if st.button("Connect to Google Drive", type="secondary") or st.session_state.get("drive_connected", False):
            try:
                path = Path(download_drive_database(file_id, credentials_json))
                st.session_state["drive_connected"] = True
                st.success("Google Drive database connected.")
            except Exception as exc:
                st.error(f"Google Drive download failed: {type(exc).__name__}: {exc}")
                st.stop()
    else:
        upload = st.file_uploader("Input-only graph HDF5 (.h5 / .hdf5)", type=["h5", "hdf5"])
        if upload is not None:
            upload_signature = (upload.name, upload.size)
            if st.session_state.get("upload_signature") != upload_signature:
                path = Path(tempfile.mkdtemp(prefix="ssi_uploaded_hdf5_")) / "input.h5"
                with path.open("wb") as out:
                    while True:
                        chunk = upload.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                st.session_state["upload_path"] = str(path)
                st.session_state["upload_signature"] = upload_signature
            path = Path(st.session_state["upload_path"])

    if path is not None:
        try:
            with h5py.File(path, "r") as f:
                cases = sorted(k for k in f.keys() if isinstance(f[k], h5py.Group) and "inputs" in f[k] and "geometry" in f[k])
            if not cases:
                st.error("No compatible simulation groups containing inputs and geometry were found.")
                st.stop()
            st.caption(f"Found {len(cases)} compatible simulations.")
            cid = st.selectbox("Case ID", cases)
            if st.button("Predict", type="primary"):
                names = sorted(models) if mode == "Compare all models" else [model]
                results = {}
                with st.spinner("Loading saved checkpoints and predicting..."):
                    for name in names:
                        results[name] = predict_folds(path, cid, root, name, fold=fold if mode == "Single fold" else None)
                for name, result in results.items():
                    st.subheader(display_model_name(name))
                    ux, uy = result["mean_m"]
                    a, b = st.columns(2)
                    a.metric("Peak |Ux| (mm)", f"{1000*ux:.3f}")
                    b.metric("Peak |Uy| (mm)", f"{1000*uy:.3f}")
                    st.write("Across-fold SD (mm):", [round(x*1000, 3) for x in result["fold_std_m"]])
                    render_model_table([{"fold": f, "Ux (mm)": 1000*v[0], "Uy (mm)": 1000*v[1]} for f, v in zip(result["folds"], result["predictions_m"])], hide_index=True)
                st.download_button("Download results JSON", json.dumps({"case_id": cid, "results": results}, indent=2), file_name=f"{cid}_predictions.json", mime="application/json")
        except Exception as exc:
            st.error(f"Prediction failed: {type(exc).__name__}: {exc}")
    else:
        st.info("Connect to Google Drive or upload a compatible input-only graph HDF5 file to begin.")
    st.caption("Fold disagreement is not a calibrated confidence interval. GPR per-fold predictive standard deviations are included in downloaded JSON.")


@st.cache_data(show_spinner="Downloading comparison CSV from Google Drive…", ttl=3600)
def load_comparison_csv(file_id: str, credentials_json: str) -> pd.DataFrame:
    if file_id == "__comparison_bundle__":
        return pd.read_csv(BUNDLE_DATA_ROOT / "comparison_metrics_V2.csv")
    if file_id == "__overfitting_bundle__":
        return pd.read_csv(BUNDLE_DATA_ROOT / "overfitting_predictions_V2.csv")
    info = json.loads(credentials_json)
    credentials = service_account.Credentials.from_service_account_info(
        info, scopes=["https://www.googleapis.com/auth/drive.readonly"]
    )
    session = AuthorizedSession(credentials)
    response = session.get(
        f"https://www.googleapis.com/drive/v3/files/{file_id}",
        params={"alt": "media"}, timeout=120,
    )
    response.raise_for_status()
    df = pd.read_csv(io.BytesIO(response.content))
    required = {"simulation_id", "model", "fold", "actual_Ux_mm", "actual_Uy_mm",
                "predicted_Ux_mm", "predicted_Uy_mm"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Comparison CSV is missing columns: {sorted(missing)}")
    for col in required - {"simulation_id", "model", "fold"}:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


from range_metrics_threshold import ZERO_THRESHOLD_MM, calculate_range_metrics


def zero_small_displacements(values):
    """Treat absolute displacements below 0.1 mm as exactly zero."""
    values = np.asarray(values, dtype=float).copy()
    values[np.abs(values) < ZERO_THRESHOLD_MM] = 0.0
    return values


def metric_values(actual, predicted):
    actual = zero_small_displacements(actual)
    predicted = zero_small_displacements(predicted)
    good = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[good], predicted[good]
    if len(actual) == 0:
        return (float("nan"), float("nan"), float("nan"), float("nan"),
                0, float("nan"), float("nan"))
    residual = actual - predicted
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    residual_std = float(np.std(residual, ddof=1)) if len(residual) > 1 else float("nan")
    ss_total = float(np.sum((actual - np.mean(actual)) ** 2))
    r2 = float(1 - np.sum(residual ** 2) / ss_total) if ss_total > 0 else float("nan")
    nonzero = actual != 0.0  # MAPE is undefined for zero actual values
    mape = float(100 * np.mean(np.abs(residual[nonzero] / actual[nonzero]))) if nonzero.any() else float("nan")
    mae = float(np.mean(np.abs(residual)))
    denominator = np.abs(actual) + np.abs(predicted)
    smape_terms = np.zeros_like(residual, dtype=float)
    comparable = denominator > 0.0
    smape_terms[comparable] = 200.0 * np.abs(residual[comparable]) / denominator[comparable]
    smape = float(np.mean(smape_terms))
    return r2, mape, rmse, residual_std, int(nonzero.sum()), mae, smape


def plot_comparison(data: pd.DataFrame, direction: str, title: str, axis_ranges=None, legend_rmse=False, distinguish_splits=False):
    """Publication-style actual/predicted scatter plot with external legend."""
    actual_col = f"actual_{direction}_mm"
    pred_col = f"predicted_{direction}_mm"
    fig = go.Figure()
    metrics = []
    min_val, max_val = float("inf"), float("-inf")
    palette = ["#1565C0", "#C62828", "#2E7D32", "#7B1FA2", "#E65100", "#00838F", "#5D4037", "#3949AB", "#AD1457", "#558B2F", "#6D4C41", "#00897B", "#5E35B1", "#F4511E", "#546E7A"]
    model_names = sorted(data["model"].astype(str).unique().tolist())
    symbols = ["circle-open", "square-open", "diamond-open", "triangle-up-open", "triangle-down-open", "cross-open", "x-open", "star-open", "hexagon-open", "pentagon-open", "hourglass-open", "bowtie-open", "circle", "square", "diamond"]
    model_colors = {name: palette[i % len(palette)] for i, name in enumerate(model_names)}
    model_symbols = {name: symbols[i % len(symbols)] for i, name in enumerate(model_names)}
    legend_count = 0

    for label, subset in data.groupby("series", sort=False):
        actual = zero_small_displacements(subset[actual_col].to_numpy(dtype=float))
        predicted = zero_small_displacements(subset[pred_col].to_numpy(dtype=float))
        valid = np.isfinite(actual) & np.isfinite(predicted)
        actual, predicted = actual[valid], predicted[valid]
        if not len(actual):
            continue
        r2, mape, rmse, residual_std, mape_cases, mae, smape = metric_values(actual, predicted)
        metrics.append({"Series": label, "Cases": len(actual), "MAPE valid cases": mape_cases,
                        "R²": r2, "MAPE (%)": mape, "RMSE (mm)": rmse,
                        "MAE (mm)": mae, "sMAPE (%)": smape,
                        "Error SD (mm)": residual_std})
        model = str(subset["model"].iloc[0])
        fold_label = str(subset["fold"].iloc[0]) if " / fold_" in label else "mean"
        marker_symbol = model_symbols.get(model, "circle-open")
        if distinguish_splits:
            # Dataset split is identifiable by marker shape; model stays color-coded.
            split = str(subset["split"].iloc[0]).lower()
            split_symbols = {"train": "circle-open",
                             "validation": "diamond-open",
                             "test": "square-open"}
            marker_symbol = split_symbols.get(split, marker_symbol)
        color = model_colors.get(model, "#555555")
        # Keep existing legends untouched; optionally show RMSE for overfitting plots.
        display_label = display_series_name(label)
        legend_label = (f"{display_label} | RMSE={rmse:.3f} mm"
                        if legend_rmse else display_label)
        fig.add_trace(go.Scattergl(
            x=actual, y=predicted, mode="markers", name=legend_label,
            customdata=subset.loc[valid, ["simulation_id"]].to_numpy(),
            hovertemplate="Case: %{customdata[0]}<br>Actual: %{x:.3f} mm"
                          "<br>Predicted: %{y:.3f} mm<extra>%{fullData.name}</extra>",
            marker={"symbol": marker_symbol, "size": 8 if fold_label == "mean" else 7,
                    "color": color, "line": {"color": color, "width": 1.2},
                    "opacity": 0.7},
        ))
        min_val = min(min_val, float(actual.min()), float(predicted.min()))
        max_val = max(max_val, float(actual.max()), float(predicted.max()))
        legend_count += 1

    if np.isfinite(min_val) and np.isfinite(max_val):
        pad = max((max_val - min_val) * 0.04, 0.05)
        lower = min(0.0, min_val - pad)
        upper = max_val + pad
        fig.add_trace(go.Scatter(
            x=[lower, upper], y=[lower, upper], mode="lines", name="Ideal (1:1)",
            line={"color": "#505050", "dash": "dash", "width": 1.6},
            hoverinfo="skip",
        ))
        fig.update_xaxes(range=[lower, upper])
        fig.update_yaxes(range=[lower, upper])

    axis_style = dict(
        showgrid=True, gridcolor="#C6C6C6", griddash="dash", gridwidth=1,
        showline=True, mirror=True, linecolor="#222222", linewidth=1.2,
        ticks="outside", ticklen=5, tickcolor="#222222", zeroline=False,
        tickfont={"family": "Courier New, Courier, monospace", "size": 14, "color": "#000000"},
        title_font={"family": "Courier New, Courier, monospace", "size": 17, "color": "#000000"},
        automargin=True,
    )
    fig.update_layout(
        template="plotly_white",
        title={"text": title, "x": 0.43, "xanchor": "center",
               "font": {"family": "Courier New, Courier, monospace", "size": 20,
                        "color": "#000000"}},
        xaxis_title=f"Actual peak |{direction}| displacement (mm)",
        yaxis_title=f"Predicted peak |{direction}| displacement (mm)",
        font={"family": "Courier New, Courier, monospace", "size": 14, "color": "#000000"},
        plot_bgcolor="white", paper_bgcolor="white",
        legend={"orientation": "v", "x": 1.02, "xanchor": "left",
                "y": 1, "yanchor": "top",
                "font": {"family": "Courier New, Courier, monospace", "size": 12, "color": "#000000"},
                "bgcolor": "rgba(255,255,255,0)",
                "title": {"text": "Model / fold"}},
        height=max(650, min(1150, 180 + legend_count * 26)),
        margin={"l": 95, "r": 260, "t": 85, "b": 95},
        hovermode="closest",
    )
    fig.update_xaxes(**axis_style)
    if axis_ranges is None:
        # Keep the original equal-scale plot in automatic mode.
        fig.update_yaxes(**axis_style, scaleanchor="x", scaleratio=1)
    else:
        # Custom ranges are independent: Plotly scaleanchor would override one range.
        fig.update_yaxes(**axis_style, scaleanchor=False)
        fig.update_xaxes(range=list(axis_ranges[0]), autorange=False)
        fig.update_yaxes(range=list(axis_ranges[1]), autorange=False)
    return apply_reference_plot_style(fig), pd.DataFrame(metrics)


def comparison_axis_controls(direction: str):
    """Optional independent x/y axis bounds in millimetres for one plot."""
    with st.expander(f"{direction} axis range settings", expanded=False):
        manual = st.checkbox("Set custom axis ranges (mm)", key=f"{direction}_manual_axes")
        if not manual:
            st.caption("Automatic range with equal X and Y scales.")
            return None
        left, right = st.columns(2)
        with left:
            st.markdown("**X axis — actual (mm)**")
            xmin = st.number_input("Minimum X", value=0.0, step=0.5,
                                   format="%.4f", key=f"{direction}_xmin")
            xmax = st.number_input("Maximum X", value=20.0, step=0.5,
                                   format="%.4f", key=f"{direction}_xmax")
        with right:
            st.markdown("**Y axis — predicted (mm)**")
            ymin = st.number_input("Minimum Y", value=0.0, step=0.5,
                                   format="%.4f", key=f"{direction}_ymin")
            ymax = st.number_input("Maximum Y", value=20.0, step=0.5,
                                   format="%.4f", key=f"{direction}_ymax")
        if xmin >= xmax or ymin >= ymax:
            st.error("Axis maximum must be greater than its minimum.")
            return None
        st.caption("Custom X and Y limits are independent; this changes only the view, not the metrics.")
        return ((xmin, xmax), (ymin, ymax))


def plot_metrics_radar(metrics: pd.DataFrame, direction: str, distinguish_splits=False):
    """Compare selected model/fold series using relative 0-1 desirability scores."""
    columns = ["R²", "MAPE (%)", "RMSE (mm)", "Error SD (mm)"]
    labels = ["R² ↑", "MAPE ↓", "RMSE ↓", "Std ↓"]
    # Normalize *per metric* across the currently selected model/fold series.
    # Higher is better for R²; lower is better for the three error metrics.
    scores = pd.DataFrame(index=metrics.index)
    for col in columns:
        values = pd.to_numeric(metrics[col], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(values)
        scaled = np.full(len(values), np.nan, dtype=float)
        if valid.any():
            lo, hi = float(values[valid].min()), float(values[valid].max())
            if np.isclose(hi, lo):
                scaled[valid] = 1.0  # No discrimination when all values tie.
            elif col == "R²":
                scaled[valid] = (values[valid] - lo) / (hi - lo)
            else:
                scaled[valid] = (hi - values[valid]) / (hi - lo)
        scores[col] = scaled

    palette = ["#1565C0", "#C62828", "#2E7D32", "#7B1FA2",
               "#E65100", "#00838F", "#5D4037"]
    names = ["gnn_tcn", "gpr", "graph_operator", "graph_transformer",
             "meshgraphnet", "mlp", "tcn_lstm"]
    shapes = ["circle-open", "square-open", "diamond-open", "triangle-up-open",
              "triangle-down-open", "cross-open", "x-open"]
    colors = dict(zip(names, palette))
    symbols = dict(zip(names, shapes))
    fig = go.Figure()
    for i, row in metrics.iterrows():
        model = str(row["Series"]).split(" / ")[0]
        split = str(row.get("split", "")).lower()
        line_styles = {"train": "dot", "validation": "dash", "test": "solid"}
        style = line_styles.get(split, "solid") if distinguish_splits else "solid"
        series_color = ({"train": "#1565C0", "validation": "#111111",
                         "test": "#D32F2F"}.get(split, "#555555")
                        if distinguish_splits else colors.get(model, "#555555"))
        values = scores.loc[i, columns].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            continue
        radial = values.tolist() + [float(values[0])]
        fig.add_trace(go.Scatterpolar(
            r=radial,
            theta=labels + [labels[0]],
            mode="lines+markers",
            name=display_series_name(row["Series"]),
            line={"color": colors.get(model, "#555555"), "width": 2.2, "dash": style},
            marker={"symbol": symbols.get(model, "circle-open"), "size": 8,
                    "color": series_color},
            opacity=0.8,
            hovertemplate="%{theta}<br>Relative score: %{r:.3f}<extra>%{fullData.name}</extra>",
        ))
    fig.update_layout(
        template="plotly_white",
        title={"text": f"Peak |{direction}| — ML model performance (radar)", "x": 0.42,
               "font": {"family": "Courier New, Courier, monospace", "size": 19, "color": "#000000"}},
        font={"family": "Courier New, Courier, monospace", "size": 13, "color": "#000000"},
        polar={"bgcolor": "white",
               "radialaxis": {"range": [0, 1], "tickvals": [0, 0.25, 0.5, 0.75, 1],
                              "gridcolor": "#D0D0D0", "griddash": "dash",
                              "angle": 45, "tickfont": {"size": 12, "color": "#000000"}},
               "angularaxis": {"gridcolor": "#D0D0D0",
                               "tickfont": {"size": 14, "color": "#000000"}}},
        legend={"orientation": "v", "x": 0.02, "y": 0.98,
                "xanchor": "left", "yanchor": "top",
                "bgcolor": "rgba(255,255,255,0.92)",
                "bordercolor": "#222222", "borderwidth": 1,
                "title": {"text": "Model / dataset" if distinguish_splits else "Model / fold"},
                "font": {"family": "Courier New, Courier, monospace",
                         "size": 13, "color": "#000000"}},
        margin={"l": 65, "r": 255, "t": 90, "b": 65},
        height=680,
        paper_bgcolor="white",
    )
    return fig


with tab_compare:
    st.subheader("Actual vs. predicted peak displacements")
    st.caption("Held-out predictions from the new cluster run; changing selections does not retrain or rerun inference.")
    st.caption("Error SD (mm) is the sample standard deviation of actual minus predicted displacement errors (n − 1 denominator).")
    st.caption("For plots and all metrics, values with |displacement| < 0.1 mm are set to 0. "
               "MAPE excludes actual values below 0.1 mm; 'MAPE valid cases' shows its denominator. "
               "The downloadable CSV retains original, unmodified values.")
    st.warning("These are held-out, out-of-fold predictions. The three GPR hybrids are cross-fitted from other folds; inspect the range metrics for performance across displacement decades.")
    try:
        comparison_file_id = "__comparison_bundle__"
        comparison_creds = ""
    except (KeyError, FileNotFoundError):
        st.error("Could not load comparison results from the V2 archive.")
    else:
        if st.button("Load comparison database", key="load_comparison") or st.session_state.get("comparison_loaded", False):
            try:
                df = load_comparison_csv(comparison_file_id, comparison_creds)
                st.session_state["comparison_loaded"] = True
                st.caption(f"Loaded {len(df):,} model-fold predictions across {df.simulation_id.nunique():,} simulations.")
                model_options = sorted(df["model"].unique().tolist())
                selected_models = st.multiselect(
                    "Models", model_options, default=model_options,
                    format_func=display_model_name)
                fold_options = sorted(df["fold"].unique().tolist())
                selected_folds = st.multiselect("Folds (select any combination)", fold_options, default=fold_options)
                display_mode = st.radio("Fold display", ["Mean of selected folds", "Each selected fold", "Both"], horizontal=True)
                if not selected_models or not selected_folds:
                    st.info("Select at least one model and one fold to view plots.")
                else:
                    filtered = df[df["model"].isin(selected_models) & df["fold"].isin(selected_folds)].copy()
                    series_parts = []
                    if display_mode in ("Each selected fold", "Both"):
                        indiv = filtered.copy()
                        indiv["series"] = indiv["model"] + " / " + indiv["fold"]
                        series_parts.append(indiv)
                    if display_mode in ("Mean of selected folds", "Both"):
                        averaged = filtered.groupby(["simulation_id", "model"], as_index=False).agg(
                            actual_Ux_mm=("actual_Ux_mm", "first"),
                            actual_Uy_mm=("actual_Uy_mm", "first"),
                            predicted_Ux_mm=("predicted_Ux_mm", "mean"),
                            predicted_Uy_mm=("predicted_Uy_mm", "mean"),
                        )
                        averaged["series"] = averaged["model"] + " / mean"
                        series_parts.append(averaged)
                    chart_df = pd.concat(series_parts, ignore_index=True)
                    x_tab, y_tab = st.tabs(["Peak |Ux|", "Peak |Uy|"])
                    with x_tab:
                        x_ranges = comparison_axis_controls("Ux")
                        fig_x, metrics_x = plot_comparison(
                            chart_df, "Ux", "Peak |Ux|: actual vs. predicted", axis_ranges=x_ranges)
                        render_model_plot(fig_x, use_container_width=True, key="comparison_scatter_Ux")
                        render_model_table(metrics_x, hide_index=True)
                        st.subheader("Model performance spider plot — Ux")
                        st.caption("Relative scores (0–1) within the displayed model/fold selection; "
                                   "higher is better on every spoke. R² is maximized; MAPE, RMSE, "
                                   "and error SD are minimized. Tied metrics score 1 for all series. "
                                   "Use the table above for actual values and units.")
                        render_model_plot(plot_metrics_radar(metrics_x, "Ux"), use_container_width=True, key="comparison_radar_Ux")
                    with y_tab:
                        y_ranges = comparison_axis_controls("Uy")
                        fig_y, metrics_y = plot_comparison(
                            chart_df, "Uy", "Peak |Uy|: actual vs. predicted", axis_ranges=y_ranges)
                        render_model_plot(fig_y, use_container_width=True, key="comparison_scatter_Uy")
                        render_model_table(metrics_y, hide_index=True)
                        st.subheader("Model performance spider plot — Uy")
                        st.caption("Relative scores (0–1) within the displayed model/fold selection; "
                                   "higher is better on every spoke. R² is maximized; MAPE, RMSE, "
                                   "and error SD are minimized. Tied metrics score 1 for all series. "
                                   "Use the table above for actual values and units.")
                        render_model_plot(plot_metrics_radar(metrics_y, "Uy"), use_container_width=True, key="comparison_radar_Uy")
                    st.download_button("Download selected predictions (CSV)",
                                       model_table_csv(chart_df),
                                       file_name="ssi_selected_predictions.csv", mime="text/csv")
            except Exception as exc:
                st.error(f"Could not load or plot comparison database: {type(exc).__name__}: {exc}")

# Independent overfitting analysis: uses a separate, split-labeled CSV.
# The existing prediction and all-data comparison tabs are deliberately unchanged.
OVERFITTING_DRIVE_FILE_ID = "__archive_predictions__"



def overfit_axis_controls(direction):
    """A single common mm axis range keeps actual and predicted comparable."""
    with st.expander(f"{direction} axis range settings", expanded=False):
        manual = st.checkbox(
            "Set a common X and Y axis range (mm)",
            key=f"overfit_{direction}_manual_axes")
        if not manual:
            st.caption("Automatic: both axes use identical bounds and unit scale.")
            return None
        left, right = st.columns(2)
        with left:
            lower = st.number_input(
                "Minimum for both axes", value=0.0, step=0.5,
                format="%.4f", key=f"overfit_{direction}_common_min")
        with right:
            upper = st.number_input(
                "Maximum for both axes", value=20.0, step=0.5,
                format="%.4f", key=f"overfit_{direction}_common_max")
        if lower >= upper:
            st.error("Maximum must exceed minimum.")
            return None
        st.caption("The same numerical limits apply to X and Y. Metrics are unaffected.")
        return ((lower, upper), (lower, upper))


def overfit_metrics_table(data, direction, group_columns):
    """Raw, unnormalized performance metrics for each requested group."""
    rows = []
    for group_key, group in data.groupby(group_columns, sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        a = group[f"actual_{direction}_mm"].to_numpy(dtype=float)
        p = group[f"predicted_{direction}_mm"].to_numpy(dtype=float)
        r2, mape, rmse, sd, n_mape, mae, smape = metric_values(a, p)
        row = dict(zip(group_columns, group_key))
        if "fold" not in group_columns and "fold" in group.columns:
            fold_mapes = []
            for _, fold_group in group.groupby("fold", sort=True):
                fold_mape = metric_values(
                    fold_group[f"actual_{direction}_mm"].to_numpy(dtype=float),
                    fold_group[f"predicted_{direction}_mm"].to_numpy(dtype=float))[1]
                if np.isfinite(fold_mape):
                    fold_mapes.append(float(fold_mape))
            if fold_mapes:
                mape = float(np.median(fold_mapes))
                row["MAPE mean across folds (%)"] = float(np.mean(fold_mapes))
                row["MAPE folds used"] = len(fold_mapes)
        row.update({"N": len(group), "MAPE valid cases": n_mape,
                    "R²": r2, "MAPE (%)": mape, "RMSE (mm)": rmse,
                    "MAE (mm)": mae, "sMAPE (%)": smape,
                    "Error SD (mm)": sd})
        rows.append(row)
    return pd.DataFrame(rows)


def overfit_individual_ape(data, direction):
    """Simulation-level APE using the app's 0.1 mm zero-displacement rule.

    Both actual and predicted values with magnitude below 0.1 mm are zeroed.
    Cases with adjusted zero actual displacement cannot have defined APE.
    """
    columns = ["simulation_id", "model", "fold", "split"]
    actual = zero_small_displacements(pd.to_numeric(
        data[f"actual_{direction}_mm"], errors="coerce").to_numpy(dtype=float))
    predicted = zero_small_displacements(pd.to_numeric(
        data[f"predicted_{direction}_mm"], errors="coerce").to_numpy(dtype=float))
    valid = np.isfinite(actual) & np.isfinite(predicted) & (actual != 0.0)
    output = data.loc[valid, columns].copy()
    output["Actual (mm)"] = actual[valid]
    output["Predicted (mm)"] = predicted[valid]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        output["APE (%)"] = (
            100.0 * np.abs(predicted[valid] - actual[valid])
            / np.abs(actual[valid]))
    output = output.loc[np.isfinite(output["APE (%)"])].copy()
    return output


def overfit_ape_fold_histograms(errors, model, direction, folds,
 datasets,
                                bins=30, normalized=False, common_max=None):
    """Individual fold panels, each overlaying the selected dataset histograms."""
    import math
    ncols = min(3, len(folds))
    nrows = math.ceil(len(folds) / ncols)
    figure = make_subplots(
        rows=nrows, cols=ncols,
        horizontal_spacing=0.09 if ncols > 1 else 0.0,
        vertical_spacing=0.16 if nrows > 1 else 0.0,
    )
    colors = {"train": "#1565C0", "validation": "#111111", "test": "#D32F2F"}
    labels = {"train": "Training", "validation": "Validation", "test": "Testing"}
    end = max(float(common_max or 0.0), 1.0)
    step = end / int(bins)
    for index, fold in enumerate(folds):
        row, col = divmod(index, ncols)
        row += 1
        col += 1
        one_fold = errors.loc[
            errors["model"].eq(model) & errors["fold"].eq(fold)]
        visible = []
        for split in ("train", "validation", "test"):
            if split not in datasets:
                continue
            values = one_fold.loc[
                one_fold["split"].eq(split), "APE (%)"].to_numpy(dtype=float)
            if not len(values):
                continue
            visible.append(split)
            figure.add_trace(go.Histogram(
                x=values, name=labels[split], showlegend=False,
                xbins={"start": 0.0, "end": end + step, "size": step},
                marker={"color": colors[split]},
                opacity=0.50, histnorm="percent" if normalized else "",
                hovertemplate=(
                    f"{display_model_name(model)} / {fold} / {split}<br>"
                    "APE bin: %{x:.3f}%<br>Height: %{y:.2f}<extra></extra>"
                ),
            ), row=row, col=col)
        figure.update_xaxes(
            title_text="APE (%)", range=[0.0, end + step],
            ticks="outside", ticklen=5, tickcolor="#000000",
            showline=True, mirror=True, linewidth=1.2,
            linecolor="#000000", row=row, col=col)
        figure.update_yaxes(
            title_text=("Percent of cases" if normalized else "Simulations")
                       if col == 1 else "",
            showticklabels=(col == 1),
            ticks="outside", ticklen=5, tickcolor="#000000",
            showline=True, mirror=True, linewidth=1.2,
            linecolor="#000000", rangemode="tozero",
            row=row, col=col)
        key = [f"<b>Fold {str(fold).replace('fold_', '')}</b>"]
        for split in visible:
            key.append(
                f'<span style="color:{colors[split]}">■</span> '
                f'<span style="color:#000000">{labels[split]}</span>')
        if not visible:
            key.append("No valid APE values")
        suffix = "" if index == 0 else str(index + 1)
        figure.add_annotation(
            name="fold_dataset_legend",
            x=0.02, y=0.98,
            xref=f"x{suffix} domain", yref=f"y{suffix} domain",
            xanchor="left", yanchor="top",
            text="<br>".join(key), showarrow=False, align="left",
            bgcolor="rgba(255,255,255,0.88)",
            bordercolor="#BFBFBF", borderwidth=1, borderpad=4,
            font={"family": "Courier New, Courier, monospace",
                  "size": 14, "color": "#000000"},
        )
    axis_text = {"family": "Courier New, Courier, monospace",
                 "size": 14, "color": "#000000"}
    figure.update_xaxes(
        showgrid=True, gridcolor="#D0D0D0", griddash="dot",
        tickfont=axis_text,
        title_font={**axis_text, "size": 16},
        zeroline=False)
    figure.update_yaxes(
        showgrid=True, gridcolor="#D0D0D0", griddash="dot",
        tickfont=axis_text,
        title_font={**axis_text, "size": 16},
        zeroline=False)
    figure.update_layout(
        barmode="overlay", bargap=0.04,
        template="plotly_white", width=1260, height=145 + 460 * nrows,
        paper_bgcolor="white", plot_bgcolor="white",
        font={"family": "Courier New, Courier, monospace",
              "size": 15, "color": "#000000"},
        title={"text": f"{display_model_name(model)} — |{direction}| APE distribution by fold",
               "x": 0.42, "font": {"size": 23, "color": "#000000"}},
        margin={"l": 100, "r": 45, "t": 100, "b": 75},
        showlegend=False,
    )
    return apply_reference_plot_style(figure)


def overfit_gain_data(data, direction, models, folds, splits, baseline):
    """Compute paired gains by fold and dataset; never reuse test data to fit baseline."""
    actual_col = f"actual_{direction}_mm"
    pred_col = f"predicted_{direction}_mm"
    groups = {
        (model, fold, split): group
        for (model, fold, split), group in data.groupby(["model", "fold", "split"])
    }

    def scores(actual, predicted):
        actual = zero_small_displacements(actual)
        predicted = zero_small_displacements(predicted)
        error = predicted - actual
        ss = np.sum((actual - actual.mean()) ** 2)
        valid = actual != 0
        return {
            "RMSE": float(np.sqrt(np.mean(error ** 2))),
            "MAE": float(np.mean(np.abs(error))),
            "R²": float(1 - np.sum(error ** 2) / ss) if ss > 0 else np.nan,
            "MAPE": float(100 * np.mean(np.abs(error[valid] / actual[valid])))
                    if valid.any() else np.nan,
        }

    records = []
    for model in models:
        for fold in folds:
            for split in splits:
                candidate = groups.get((model, fold, split))
                if candidate is None:
                    continue
                candidate = candidate[["simulation_id", actual_col, pred_col]].copy()
                if baseline == "Training-mean predictor":
                    training = groups.get((model, fold, "train"))
                    if training is None:
                        continue
                    reference_actual = pd.to_numeric(
                        training[actual_col], errors="coerce").to_numpy(dtype=float)
                    reference_actual = reference_actual[np.isfinite(reference_actual)]
                    if not len(reference_actual):
                        continue
                    baseline_value = float(
                        np.mean(zero_small_displacements(reference_actual)))
                    for key in (actual_col, pred_col):
                        candidate[key] = pd.to_numeric(candidate[key], errors="coerce")
                    candidate = candidate.loc[
                        np.isfinite(candidate[[actual_col, pred_col]]).all(axis=1)]
                    reference = np.full(len(candidate), baseline_value, dtype=float)
                else:
                    baseline_model = baseline.removeprefix("Model: ")
                    ref = groups.get((baseline_model, fold, split))
                    if ref is None:
                        continue
                    ref = ref[["simulation_id", actual_col, pred_col]].rename(
                        columns={actual_col: "_base_actual", pred_col: "_base_pred"})
                    candidate = candidate.merge(ref, on="simulation_id",
                                                validate="one_to_one")
                    for key in (actual_col, pred_col, "_base_actual", "_base_pred"):
                        candidate[key] = pd.to_numeric(candidate[key], errors="coerce")
                    candidate = candidate.loc[
                        np.isfinite(candidate[
                            [actual_col, pred_col, "_base_actual", "_base_pred"]
                        ]).all(axis=1)]
                    candidate = candidate.loc[
                        np.isclose(candidate[actual_col],
                                   candidate["_base_actual"], rtol=1e-7, atol=1e-8)]
                    reference = candidate["_base_pred"].to_numpy(dtype=float)
                if candidate.empty:
                    continue
                actual = candidate[actual_col].to_numpy(dtype=float)
                estimated = candidate[pred_col].to_numpy(dtype=float)
                current_scores = scores(actual, estimated)
                baseline_scores = scores(actual, reference)
                for metric in ("RMSE", "MAE", "R²", "MAPE"):
                    value = current_scores[metric]
                    base = baseline_scores[metric]
                    if metric == "R²":
                        gain = value - base
                    else:
                        gain = 100 * (base - value) / base if np.isfinite(base) and base > 0 else np.nan
                    records.append({
                        "model": model, "fold": fold, "split": split,
                        "metric": metric, "gain": gain,
                        "model_metric": value, "baseline_metric": base,
                        "matched_cases": len(candidate),
                    })
    return pd.DataFrame(records)


def overfit_gain_plot(frame, direction, models, splits, baseline):
    """Mean +/- sample SD over folds; positive is improvement for all metrics."""
    metrics = [("RMSE", "RMSE reduction (%)"),
               ("MAE", "MAE reduction (%)"),
               ("R²", "R² increase"),
               ("MAPE", "MAPE reduction (%)")]
    fig = make_subplots(rows=2, cols=2, horizontal_spacing=0.17,
                        vertical_spacing=0.25)
    colors = {"train": "#1565C0", "validation": "#111111", "test": "#D32F2F"}
    names = {"train": "Training", "validation": "Validation", "test": "Testing"}
    symbols = {"train": "circle", "validation": "diamond-open", "test": "square-open"}
    shifts = {"train": -0.22, "validation": 0.0, "test": 0.22}
    for panel, (metric, label) in enumerate(metrics):
        row, col = divmod(panel, 2)
        row += 1
        col += 1
        chunk = frame.loc[(frame["metric"] == metric) & np.isfinite(frame["gain"])]
        for split in ("train", "validation", "test"):
            if split not in splits:
                continue
            xs, ys, sd, hover = [], [], [], []
            for i, model in enumerate(models):
                vals = chunk.loc[
                    (chunk["model"] == model) & (chunk["split"] == split)]
                if vals.empty:
                    continue
                means = vals["gain"].to_numpy(dtype=float)
                xs.append(float(means.mean()))
                ys.append(i + shifts[split])
                spread = float(means.std(ddof=1)) if len(means) > 1 else 0.0
                sd.append(spread)
                hover.append(f"{display_model_name(model)}, {names[split]}<br>Gain: {xs[-1]:+.3f}"
                             f"<br>Fold SD: {spread:.3f}"
                             f"<br>Folds: {len(means)}")
            if xs:
                fig.add_trace(go.Scatter(
                    x=xs, y=ys, mode="markers", name=names[split],
                    legendgroup=split, showlegend=(panel == 0),
                    marker={"symbol": symbols[split], "size": 10,
                            "color": colors[split],
                            "line": {"color": colors[split], "width": 1}},
                    error_x={"type": "data", "array": sd, "visible": True,
                             "color": colors[split], "thickness": 1.5, "width": 4},
                    customdata=hover, hovertemplate="%{customdata}<extra></extra>",
                ), row=row, col=col)
        fig.add_vline(x=0, line_color="#555555", line_dash="dash",
                      row=row, col=col)
        fig.update_xaxes(title_text=label, row=row, col=col)
        fig.update_yaxes(
            tickmode="array", tickvals=list(range(len(models))),
            ticktext=[display_model_name(model) for model in models],
            showticklabels=col == 1,
            range=[len(models) - 0.6, -0.6], row=row, col=col)
    font = {"family": "Courier New, Courier, monospace",
            "size": 13, "color": "#000000"}
    fig.update_xaxes(showgrid=True, gridcolor="#D0D0D0",
                     mirror=True, showline=True, linecolor="#000000", linewidth=1.2,
                     ticks="outside", tickfont=font,
                     title_font={**font, "size": 16})
    fig.update_yaxes(showgrid=True, gridcolor="#D0D0D0",
                     mirror=True, showline=True, linecolor="#000000", linewidth=1.2,
                     ticks="outside", tickfont=font)
    fig.update_layout(
        template="plotly_white", width=1150, height=790,
        plot_bgcolor="white", paper_bgcolor="white",
        title={"text": f"Peak |{direction}| — performance gain vs {display_model_text(baseline)}",
               "x": 0.5, "font": {"size": 19, "color": "#000000"}},
        font=font,
        legend={"orientation": "h", "x": 0.5, "xanchor": "center",
                "y": 1.06, "font": font},
        margin={"l": 135, "r": 45, "t": 110, "b": 80})
    return apply_reference_plot_style(fig)


def overfit_four_metric_fold_summary(data, direction):
    """Fold-wise metric summaries for the four-panel model comparison.

    RMSE, R2, and residual SD: arithmetic mean +/- sample SD across folds.
    MAPE: median across fold MAPEs, with the arithmetic mean also retained.
    Both use the 0.1 mm displacement threshold via metric_values.
    """
    fold_metrics = overfit_metrics_table(
        data, direction, ["model", "fold", "split"])
    metrics = ("RMSE (mm)", "R²", "MAPE (%)", "Error SD (mm)")
    result = []
    for (model, split), frame in fold_metrics.groupby(
            ["model", "split"], sort=True):
        for metric in metrics:
            values = pd.to_numeric(
                frame[metric], errors="coerce").to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            used = values
            method = "Arithmetic mean +/- sample SD"
            if metric == "MAPE (%)":
                center = float(np.median(values))
                low = float(np.min(values))
                high = float(np.max(values))
                method = (f"Median of fold MAPEs; arithmetic mean = "
                          f"{float(np.mean(values)):.3g}%")
            else:
                center = float(values.mean())
                spread = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                low, high = center - spread, center + spread
            if not np.isfinite([center, low, high]).all():
                continue
            result.append({
                "model": model, "split": split, "metric": metric,
                "point": center, "lower": low, "upper": high,
                "folds_used": len(used), "folds_finite": len(values),
                "method": method,
            })
    return pd.DataFrame(result)


def overfit_four_metric_comparison(summary, direction, selected_models,
                                   selected_splits):
    """Publication-style RMSE/R2/MAPE/residual-SD panel comparison."""
    display = MODEL_DISPLAY_NAMES
    order = [name for name in display if name in selected_models]
    order.extend(sorted(set(selected_models) - set(order)))
    four_metrics = [
        ("RMSE (mm)", 1, 1), ("R²", 1, 2),
        ("MAPE (%)", 2, 1), ("Error SD (mm)", 2, 2),
    ]
    fig = make_subplots(
        rows=2, cols=2, horizontal_spacing=0.18,
        vertical_spacing=0.25,
    )
    styles = {
        "train": ("#1565C0", "circle", "Training set", -0.23),
        "validation": ("#111111", "diamond-open", "Validation set", 0.0),
        "test": ("#D32F2F", "square-open", "Testing set", 0.23),
    }
    for metric, subplot_row, subplot_col in four_metrics:
        frame = summary.loc[summary["metric"].eq(metric)]
        for split in ("train", "validation", "test"):
            if split not in selected_splits:
                continue
            color, symbol, legend_text, shift = styles[split]
            for model in order:
                cell = frame.loc[frame["model"].eq(model) &
                                 frame["split"].eq(split)]
                if cell.empty:
                    continue
                result = cell.iloc[0]
                middle = float(result["point"])
                low, high = float(result["lower"]), float(result["upper"])
                pos = max(0.0, high - middle)
                neg = max(0.0, middle - low)
                if not np.isfinite([middle, pos, neg]).all():
                    continue
                title = display.get(model, model)
                fig.add_trace(go.Scatter(
                    x=[middle], y=[order.index(model) + shift],
                    mode="markers", name=legend_text,
                    legendgroup=split,
                    showlegend=(metric == "RMSE (mm)" and model == order[0]),
                    marker={
                        "symbol": symbol, "color": color, "size": 9,
                        "line": {"color": color, "width": 1.5},
                    },
                    error_x={
                        "type": "data", "symmetric": False,
                        "array": [pos], "arrayminus": [neg],
                        "visible": True, "color": color,
                        "thickness": 1.4, "width": 4,
                    },
                    hovertemplate=(
                        f"{title} / {legend_text}<br>{metric}: {middle:.3g}"
                        f"<br>Interval: [{low:.3g}, {high:.3g}]"
                        f"<br>Folds: {int(result['folds_used'])}"
                        f"<br>{result['method']}<extra></extra>"
                    ),
                ), row=subplot_row, col=subplot_col)
        fig.update_xaxes(
            title_text=metric, row=subplot_row, col=subplot_col)
        fig.update_yaxes(
            tickmode="array", tickvals=list(range(len(order))),
            ticktext=[display_model_name(model) for model in order],
            range=[len(order) - 0.35, -0.65],
            row=subplot_row, col=subplot_col)
    axis_style = {
        "showgrid": True, "gridcolor": "#C6C6C6",
        "griddash": "dot", "gridwidth": 1,
        "showline": True, "mirror": True, "linecolor": "#333333",
        "linewidth": 1.0, "ticks": "outside",
        "ticklen": 5, "tickcolor": "#000000", "zeroline": False,
        "tickfont": {"family": "Courier New, Courier, monospace",
                     "size": 13, "color": "#000000"},
        "title_font": {"family": "Courier New, Courier, monospace",
                       "size": 16, "color": "#000000"},
        "automargin": True,
    }
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    fig.update_layout(
        template="plotly_white", width=1180, height=800,
        paper_bgcolor="white", plot_bgcolor="white",
        font={"family": "Courier New, Courier, monospace",
              "size": 14, "color": "#000000"},
        title={"text": f"Peak |{direction}| — cross-validation performance",
               "x": 0.50, "font": {"size": 19, "color": "#000000"}},
        legend={
            "orientation": "v", "x": 0.98, "y": 0.98,
            "xanchor": "right", "yanchor": "top",
            "bgcolor": "rgba(255,255,255,0.92)",
            "bordercolor": "#C6C6C6", "borderwidth": 1,
            "font": {"size": 12, "color": "#000000"},
        },
        margin={"l": 145, "r": 45, "t": 80, "b": 75},
        hovermode="closest",
    )
    return apply_reference_plot_style(fig)


def overfit_fold_subplots(data, direction, fold_order, axis_ranges=None):
    """One actual-vs-predicted panel per selected fold; all models/splits in each."""
    import math
    splits = {"train": "circle-open", "validation": "diamond-open",
              "test": "square-open"}
    # Consistent dataset colors across every fold and every ML model.
    colors = {"train": "#1565C0", "validation": "#111111", "test": "#D32F2F"}
    # Three-column fold layout for compact side-by-side comparison.
    ncols = min(3, len(fold_order))
    nrows = math.ceil(len(fold_order) / ncols)
    fig = make_subplots(
        rows=nrows, cols=ncols,
        horizontal_spacing=0.06 if ncols > 1 else 0.0,
        vertical_spacing=0.17 if nrows > 1 else 0.0,
    )
    xcol, ycol = f"actual_{direction}_mm", f"predicted_{direction}_mm"
    global_values = []
    for panel, fold in enumerate(fold_order):
        row, col = divmod(panel, ncols)
        row += 1
        col += 1
        portion = data.loc[data["fold"].eq(fold)]
        for (model, split), points in portion.groupby(["model", "split"], sort=True):
            actual = zero_small_displacements(points[xcol].to_numpy(dtype=float))
            predicted = zero_small_displacements(points[ycol].to_numpy(dtype=float))
            valid = np.isfinite(actual) & np.isfinite(predicted)
            if not valid.any():
                continue
            actual, predicted = actual[valid], predicted[valid]
            global_values.extend((actual.min(), actual.max(), predicted.min(), predicted.max()))
            series_name = f"Fold {str(fold).replace('fold_', '')} / {split.capitalize()}"
            legend_name = "legend" if panel == 0 else f"legend{panel + 1}"
            fig.add_trace(go.Scattergl(
                x=actual, y=predicted, mode="markers",
                name=series_name, legendgroup=series_name,
                legend=legend_name, showlegend=False,
                marker={
                    "symbol": splits[split], "color": colors.get(split, "#444444"),
                    "size": 7, "opacity": 0.7,
                    "line": {"color": colors.get(split, "#444444"), "width": 1.1},
                },
                customdata=points.loc[valid, "simulation_id"].astype(str).to_numpy(),
                hovertemplate=(
                    f"Fold {fold}<br>{display_model_name(model)} / {split}<br>"
                    "Case %{customdata}<br>Actual %{x:.3f} mm"
                    "<br>Predicted %{y:.3f} mm<extra></extra>"
                ),
            ), row=row, col=col)
        fig.update_xaxes(title_text=f"Actual |{direction}| (mm)", row=row, col=col)
        fig.update_yaxes(
            title_text=f"Predicted |{direction}| (mm)" if col == 1 else "",
            showticklabels=(col == 1),
            row=row, col=col)
    if global_values:
        lo, hi = min(global_values), max(global_values)
        pad = max((hi - lo) * 0.04, 0.05)
        default_range = (min(0., lo - pad), hi + pad)
        if default_range[1] <= default_range[0]:
            default_range = (default_range[0], default_range[0] + 1.)
        # Every fold receives identical actual/predicted bounds.
        if axis_ranges is None:
            common_range = default_range
        else:
            common_range = (
                min(float(axis_ranges[0][0]), float(axis_ranges[1][0])),
                max(float(axis_ranges[0][1]), float(axis_ranges[1][1])),
            )
        x_range = y_range = common_range
        for panel, fold in enumerate(fold_order):
            row, col = divmod(panel, ncols)
            row += 1
            col += 1
            fig.add_trace(go.Scatter(
                x=[common_range[0], common_range[1]],
                y=[common_range[0], common_range[1]],
                mode="lines", line={"color": "#555555", "dash": "dash", "width": 1.4},
                showlegend=False, legendgroup=f"ideal_{panel}",
                legend="legend" if panel == 0 else f"legend{panel + 1}",
                name="Ideal (1:1)",
                hoverinfo="skip",
            ), row=row, col=col)
            fig.update_xaxes(range=list(x_range), row=row, col=col)
            fig.update_yaxes(range=list(y_range), row=row, col=col)
    axis_style = dict(
        showgrid=True, gridcolor="#C6C6C6", griddash="dash", gridwidth=1,
        showline=True, mirror=True, linecolor="#222222", linewidth=1.2,
        ticks="outside", ticklen=7, tickwidth=1.5, tickcolor="#000000",
        zeroline=False,
        tickfont={"family": "Courier New, Courier, monospace", "size": 19, "color": "#000000"},
        title_font={"family": "Courier New, Courier, monospace", "size": 19, "color": "#000000"},
        automargin=True,
    )
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    fig.update_layout(
        template="plotly_white", width=1260, height=155 + nrows * 455,
        paper_bgcolor="white", plot_bgcolor="white",
        font={"family": "Courier New, Courier, monospace", "size": 18, "color": "#000000"},
        title={"text": f"Peak |{direction}| — individual cross-validation folds",
               "x": 0.40, "font": {"size": 26, "color": "#000000"}},
        margin={"l": 105, "r": 40, "t": 95, "b": 80},
        showlegend=False,
        hovermode="closest",
    )
    # Constrain each data panel to a square, rather than a stretched rectangle.
    # Keep X/Y plotting ranges and fitted diagonal consistent for every fold.
    for panel, fold in enumerate(fold_order):
        row, col = divmod(panel, ncols)
        row += 1
        col += 1
        xaxis_ref = "x" if panel == 0 else f"x{panel + 1}"
        fig.update_yaxes(
            scaleanchor=xaxis_ref, scaleratio=1,
            constrain="domain", row=row, col=col)
        fig.update_xaxes(constrain="domain", row=row, col=col)
        # Legend-like annotation uses the actual subplot axes, not the
        # surrounding figure. It stays inside the top-left of every panel.
        available = set(data.loc[data["fold"].eq(fold), "split"].astype(str))
        legend_lines = [f"<b>Fold {str(fold).replace('fold_', '')}</b>"]
        for split, color, marker, label in (
                ("train", "#1565C0", "○", "Training"),
                ("validation", "#111111", "◇", "Validation"),
                ("test", "#D32F2F", "□", "Testing")):
            if split in available:
                legend_lines.append(
                    f'<span style="color:{color}">{marker}</span> '
                    f'<span style="color:#000000">{label}</span>')
        legend_lines.append(
            '<span style="color:#555555">┄┄</span> '
            '<span style="color:#000000">Ideal (1:1)</span>')
        suffix = "" if panel == 0 else str(panel + 1)
        fig.add_annotation(
            name="fold_dataset_legend",
            x=0.02, y=0.98,
            xref=f"x{suffix} domain", yref=f"y{suffix} domain",
            xanchor="left", yanchor="top",
            text="<br>".join(legend_lines), showarrow=False,
            align="left", bgcolor="rgba(255,255,255,0.91)",
            bordercolor="#C6C6C6", borderwidth=1, borderpad=5,
            font={"family": "Courier New, Courier, monospace",
                  "size": 17, "color": "#000000"},
        )
    return apply_reference_plot_style(fig)


def overfit_plot_data(data, fold_detail):
    """Build trace labels without ever averaging across train/validation/test."""
    result = data.copy()
    if fold_detail:
        result["series"] = (result["model"] + " / " + result["fold"] +
                            " / " + result["split"])
    else:
        result["series"] = result["model"] + " / " + result["split"]
    return result


with tab_range:
    st.subheader("Held-out displacement-range metrics — all 15 predictors")
    metrics_path = BUNDLE_DATA_ROOT / "range_aware_ensemble" / "range_ensemble_predictions.csv"
    if not metrics_path.is_file():
        st.error("range_ensemble_predictions.csv is missing from the cluster archive.")
    else:
        range_metrics = calculate_range_metrics(pd.read_csv(metrics_path))
        st.caption("Simulation and predicted displacement magnitudes below 0.1 mm are set to zero before calculating metrics and assigning ranges. MAPE excludes zero simulation values; log metrics exclude zero or negative simulation or predicted values. n, n_ape and n_log report the cases used.")
        if range_metrics.empty:
            st.warning("No finite predictions available for range metrics.")
            st.stop()
        mcol, ocol = st.columns(2)
        with mcol:
            names = sorted(range_metrics["model"].dropna().astype(str).unique())
            chosen = st.multiselect(
                "Models / ensemble", names, default=names,
                format_func=display_model_name, key="v2_range_models")
        with ocol:
            outputs = sorted(range_metrics["output"].dropna().astype(str).unique())
            chosen_outputs = st.multiselect("Outputs", outputs, default=outputs, key="v2_range_outputs")
        ranges = sorted(range_metrics["range"].dropna().astype(str).unique())
        chosen_ranges = st.multiselect("Actual displacement ranges", ranges, default=ranges, key="v2_range_bins")
        metric_candidates = [c for c in ("rmse_log10", "mae_log10", "mean_ape_percent", "rmse_m", "mae_m") if c in range_metrics.columns]
        if not metric_candidates:
            st.error(f"No recognized range metric columns in {metrics_path.name}: {list(range_metrics.columns)}")
        else:
            metric_name = st.selectbox("Metric to plot", metric_candidates, key="v2_range_metric")
            selected_metrics = range_metrics[range_metrics["model"].isin(chosen)
                & range_metrics["output"].isin(chosen_outputs)
                & range_metrics["range"].astype(str).isin(chosen_ranges)]
            render_model_table(selected_metrics, hide_index=True, use_container_width=True)
            for output in chosen_outputs:
                subset = selected_metrics[selected_metrics["output"] == output]
                fig = go.Figure()
                for model_name, rows in subset.groupby("model", sort=True):
                    rows = rows.sort_values("range", key=lambda s: s.astype(str))
                    fig.add_trace(go.Scatter(x=rows["range"], y=rows[metric_name],
                        mode="lines+markers", name=display_model_name(model_name)))
                fig.update_layout(title=f"{output}: {metric_name} by actual displacement range",
                    xaxis_title="Actual displacement range (m)", yaxis_title=metric_name,
                    template="plotly_white", height=600, xaxis={"tickangle": -35})
                fig.update_xaxes(showline=True, mirror=True, linecolor="#222222",
                                 linewidth=1.2, ticks="outside", gridcolor="#D0D0D0",
                                 griddash="dot")
                fig.update_yaxes(showline=True, mirror=True, linecolor="#222222",
                                 linewidth=1.2, ticks="outside", gridcolor="#D0D0D0",
                                 griddash="dot")
                apply_reference_plot_style(fig)
                render_model_plot(fig, use_container_width=True, key=f"v2_range_plot_{output}")
            st.download_button("Download selected range metrics CSV",
                model_table_csv(selected_metrics),
                file_name="range_ensemble_metrics_V2.csv", mime="text/csv")

with tab_overfit:
    st.subheader("Overfitting analysis — training, validation, and held-out test")
    st.caption("Training predictions are shown for the 12 checkpointed predictors when the cluster export includes them. The three GPR prediction-level hybrids are evaluated on held-out folds only.")
    st.caption("All metrics and plot values use |U| < 0.1 mm → 0 mm for both actual and "
               "predicted Ux/Uy. MAPE excludes adjusted zero actual values. "
               "Error SD is sample SD of prediction residuals.")
    st.warning("Validation data were used for model tuning/early stopping. "
               "Held-out test data are the more appropriate estimate of generalization. "
               "When pooling folds, training and validation cases can repeat across folds; "
               "pooled metrics weight each fold-case prediction, not each unique simulation.")
    try:
        overfit_creds = ""
        overfit_id = "__overfitting_bundle__"
    except (KeyError, FileNotFoundError):
        st.error("Google service-account credentials are missing from Streamlit Secrets.")
    else:
        if (st.button("Load training / validation / test data", key="load_overfit")
                or st.session_state.get("overfit_loaded", False)):
            try:
                of = load_comparison_csv(overfit_id, overfit_creds).copy()
                if "split" not in of.columns:
                    raise ValueError("Expected a split column in the new CSV.")
                of["split"] = of["split"].astype(str).str.lower().str.strip()
                expected_splits = {"train", "validation", "test"}
                if not set(of["split"].unique()).issubset(expected_splits):
                    raise ValueError(f"Unexpected split labels: {sorted(of['split'].unique())}")
                keys = ["simulation_id", "model", "fold"]
                if of.duplicated(keys).any():
                    raise ValueError("Duplicate model/fold/simulation rows in CSV.")
                st.session_state["overfit_loaded"] = True
                st.success(f"Loaded {len(of):,} predictions from {of.simulation_id.nunique():,} simulations.")
                breakdown = of.groupby("split", sort=False).size().rename("Predictions").reset_index()
                render_model_table(breakdown, hide_index=True)
                if "train" not in set(of["split"]):
                    st.warning(
                        "This archive has no per-simulation training predictions. "
                        "Use the prediction-only export script on the cluster, then "
                        "include its train-inclusive CSV in a refreshed archive.")
                c_models, c_folds = st.columns(2)
                with c_models:
                    chosen_models = st.multiselect(
                        "Models — overfitting tab",
                        sorted(of["model"].unique()), default=sorted(of["model"].unique()),
                        format_func=display_model_name,
                        key="overfit_models")
                with c_folds:
                    chosen_folds = st.multiselect(
                        "Folds — overfitting tab",
                        sorted(of["fold"].unique()), default=sorted(of["fold"].unique()),
                        key="overfit_folds")
                selected_splits = st.multiselect(
                    "Datasets to compare",
                    ["train", "validation", "test"],
                    default=["train", "validation", "test"],
                    key="overfit_splits")
                st.caption("Each selected model has its own expandable plot containing separate fold subplots. Use these selectors to hide or restore models, folds, and datasets.")
                if not chosen_models or not chosen_folds or not selected_splits:
                    st.info("Select at least one model, fold, and dataset.")
                else:
                    selected = of[
                        of["model"].isin(chosen_models)
                        & of["fold"].isin(chosen_folds)
                        & of["split"].isin(selected_splits)
                    ].copy()
                    st.markdown("#### Simulation-level APE histogram settings")
                    hleft, hright = st.columns(2)
                    with hleft:
                        ape_bins = st.slider(
                            "Histogram bins", min_value=10, max_value=80,
                            step=5, value=30, key="overfit_ape_bin_count")
                    with hright:
                        ape_hist_mode = st.radio(
                            "Histogram bar heights",
                            ["Number of simulations", "Percentage within each dataset"],
                            horizontal=True, key="overfit_ape_hist_mode")
                    st.caption(
                        "These histograms use the same 0.1 mm zero rule as "
                        "the rest of this tab. Both actual and predicted "
                        "displacements below this magnitude are set to zero. "
                        "Cases with adjusted-zero actual displacement or "
                        "nonfinite errors are excluded. Mean APE is MAPE.")
                    ux_view, uy_view = st.tabs(["Training / validation / test — Ux",
                                                "Training / validation / test — Uy"])
                    for direction, area in [("Ux", ux_view), ("Uy", uy_view)]:
                        with area:
                            st.markdown(f"### Peak |{direction}| performance")
                            st.caption(
                                "One independent plot per selected ML model, with a "
                                "separate subplot for every selected fold (up to five). "
                                "Use the model/fold selectors above to add or remove "
                                "plots and fold panels.")
                            st.caption("Training: blue ○ circle; validation: black ◇ diamond; "
                                       "testing: red □ square. Colors and shapes identify datasets "
                                       "consistently across all ML models and folds. The legend "
                                       "identifies each model/dataset. "
                                       "RMSE, R², MAPE, and Error SD are in the tables below.")
                            custom_ranges = overfit_axis_controls(direction)
                            for model_name in chosen_models:
                                model_rows = selected.loc[selected["model"].eq(model_name)]
                                if model_rows.empty:
                                    continue
                                with st.expander(
                                        f"{display_model_name(model_name)} — {direction} | selected fold panels",
                                        expanded=True):
                                    st.caption(
                                        f"Showing {len(chosen_folds)} fold subplot(s) "
                                        "with the selected training/validation/testing "
                                        "datasets for this model only.")
                                    plot = overfit_fold_subplots(
                                        model_rows, direction, chosen_folds,
                                        axis_ranges=custom_ranges)
                                    plot.update_layout(
                                        title={
                                            "text": f"{display_model_name(model_name)} — peak |{direction}| "
                                                    "by cross-validation fold",
                                            "x": 0.40,
                                            "font": {"size": 20},
                                        })
                                    render_model_plot(
                                        plot, use_container_width=True,
                                        key=f"overfit_plot_{direction}_{model_name}")
                            st.markdown("### Per-simulation absolute percentage error histograms")
                            ape_errors = overfit_individual_ape(selected, direction)
                            excluded_ape = len(selected) - len(ape_errors)
                            st.caption(
                                f"{len(ape_errors):,} valid simulation-level errors "
                                f"({excluded_ape:,} adjusted-zero actual or nonfinite "
                                "cases excluded). One model per figure, one fold "
                                "per panel, with training/validation/testing "
                                "distributions overlaid.")
                            if ape_errors.empty:
                                st.info("No valid percentage errors for the selected data.")
                            else:
                                max_ape = float(ape_errors["APE (%)"].max())
                                st.caption(
                                    f"Shared APE range: 0–{max_ape:,.2f}%. "
                                    "No finite outlier errors are discarded.")
                                for hist_model in chosen_models:
                                    hist_data = ape_errors.loc[
                                        ape_errors["model"].eq(hist_model)]
                                    with st.expander(
                                    f"{display_model_name(hist_model)} — |{direction}| — fold histograms",
                                            expanded=False):
                                        if hist_data.empty:
                                            st.info("No valid APE values for this model.")
                                        else:
                                            hist_figure = overfit_ape_fold_histograms(
                                                ape_errors, hist_model, direction,
                                                chosen_folds, selected_splits,
                                                bins=ape_bins,
                                                normalized=(ape_hist_mode ==
                                                    "Percentage within each dataset"),
                                                common_max=max_ape)
                                            render_model_plot(
                                                hist_figure, use_container_width=True,
                                                key=f"overfit_ape_{direction}_{hist_model}")
                                summary = ape_errors.groupby(
                                    ["model", "fold", "split"], as_index=False
                                ).agg(
                                    simulations=("APE (%)", "size"),
                                    mape_pct=("APE (%)", "mean"),
                                    median_ape_pct=("APE (%)", "median"),
                                    max_ape_pct=("APE (%)", "max"),
                                )
                                st.markdown("**Histogram statistics — threshold-adjusted MAPE (%)**")
                                render_model_table(summary, hide_index=True,
                                             use_container_width=True)
                                st.download_button(
                                    f"Download every {direction} simulation APE (CSV)",
                                    model_table_csv(ape_errors),
                                    file_name=f"ssi_overfitting_{direction}_individual_APE.csv",
                                    mime="text/csv",
                                    key=f"overfit_ape_download_{direction}")
                            st.markdown("### Four-metric comparison across the selected folds")
                            st.caption(
                                "Four panels as in the reference figure: RMSE, R², "
                                "MAPE and Error SD. Every point summarizes the "
                                "selected folds for one model/dataset. For RMSE, "
                                "R² and Error SD, bars show mean ± sample SD. "
                                "MAPE uses the median of the fold-level MAPEs; "
                                "the arithmetic mean and valid-case counts are "
                                "reported in the tables. MAE and sMAPE include "
                                "zero-displacement cases and are also reported.")
                            four_summary = overfit_four_metric_fold_summary(
                                selected, direction)
                            if four_summary.empty:
                                st.info("No finite cross-validation metrics for the selected data.")
                            else:
                                four_figure = overfit_four_metric_comparison(
                                    four_summary, direction, chosen_models,
                                    selected_splits)
                                render_model_plot(
                                    four_figure, use_container_width=True,
                                    key=f"overfit_four_metrics_{direction}")
                                st.download_button(
                                    f"Download {direction} four-panel summary (CSV)",
                                    model_table_csv(four_summary),
                                    file_name=f"ssi_four_metrics_{direction}.csv",
                                    mime="text/csv",
                                    key=f"overfit_four_metrics_export_{direction}")
                            st.markdown("### Performance gain relative to a baseline")
                            baseline_choices = ["Training-mean predictor"] + [
                                f"Model: {m}" for m in sorted(of["model"].unique())
                            ]
                            gain_baseline = st.selectbox(
                                "Baseline for gain analysis", baseline_choices,
                                format_func=display_model_text,
                                key=f"overfit_gain_baseline_{direction}")
                            st.caption(
                                "Gain is computed on paired simulation IDs within each "
                                "fold and dataset. For the training-mean baseline, "
                                "the constant predictor is fitted from training "
                                "actuals in the same model/fold only. RMSE, MAE, and "
                                "MAPE gains are percentage error reductions; R² gain "
                                "is the absolute increase. Positive values are better. "
                                "Points show fold means with ± sample SD.")
                            gain_rows = overfit_gain_data(
                                of, direction, chosen_models, chosen_folds,
                                selected_splits, gain_baseline)
                            if gain_rows.empty or not np.isfinite(gain_rows["gain"]).any():
                                st.info("No valid matched baseline comparisons for the selection.")
                            else:
                                render_model_plot(
                                    overfit_gain_plot(
                                        gain_rows, direction, chosen_models,
                                        selected_splits, gain_baseline),
                                    use_container_width=True,
                                    key=f"overfit_gain_plot_{direction}")
                                st.download_button(
                                    f"Download {direction} fold-wise gain (CSV)",
                                    model_table_csv(gain_rows),
                                    file_name=f"ssi_gain_{direction}.csv",
                                    mime="text/csv",
                                    key=f"overfit_gain_download_{direction}")
                            st.markdown("**Metrics per model, fold, and dataset**")
                            per_fold = overfit_metrics_table(
                                selected, direction, ["model", "fold", "split"])
                            render_model_table(per_fold, hide_index=True)
                            st.markdown("**Pooled selected-fold metrics by model and dataset**")
                            pooled = overfit_metrics_table(
                                selected, direction, ["model", "split"])
                            render_model_table(pooled, hide_index=True)
                            if not pooled.empty:
                                radar_input = pooled.copy()
                                radar_input["Series"] = (radar_input["model"] +
                                                         " / " + radar_input["split"])
                                st.markdown("**Four-metric spider plot (relative 0–1 scores)**")
                                st.caption("Higher relative scores are better. Training: blue/dotted; "
                                           "validation: black/dashed; testing: red/solid. "
                                           "Model marker shapes remain distinct. "
                                           "Actual metrics are in the tables above.")
                                render_model_plot(
                                    plot_metrics_radar(radar_input, direction, distinguish_splits=True),
                                    use_container_width=True,
                                    key=f"overfit_radar_{direction}")
                            if {"train", "test"}.issubset(set(selected["split"])):
                                pivot = per_fold.pivot_table(
                                    index=["model", "fold"], columns="split",
                                    values=["R²", "RMSE (mm)", "Error SD (mm)"],
                                    aggfunc="first")
                                gap = pd.DataFrame(index=pivot.index)
                                for metric in ["R²", "RMSE (mm)", "Error SD (mm)"]:
                                    if (metric, "train") in pivot.columns and (metric, "test") in pivot.columns:
                                        sign = -1 if metric == "R²" else 1
                                        gap[f"Test − Train {metric}"] = (
                                            sign * (pivot[(metric, "test")] -
                                                    pivot[(metric, "train")]))
                                if not gap.empty:
                                    st.markdown("**Overfitting gap: held-out test versus training**")
                                    st.caption("Positive gap: R² decreased, or RMSE/Error SD "
                                               "increased on test relative to training.")
                                render_model_table(gap.reset_index(), hide_index=True)
                            st.download_button(
                                f"Download {direction} per-fold metrics CSV",
                                model_table_csv(per_fold),
                                file_name=f"ssi_overfit_{direction}_metrics.csv",
                                mime="text/csv", key=f"overfit_download_{direction}")
                    st.download_button(
                        "Download selected split-labeled predictions CSV",
                        model_table_csv(selected),
                        file_name="ssi_train_validation_test_selected.csv",
                        mime="text/csv", key="overfit_download_predictions")
            except Exception as exc:
                st.error(f"Could not load overfitting analysis data: "
                         f"{type(exc).__name__}: {exc}")
                st.caption("If Google Drive returns HTTP 404, verify the new CSV is shared "
                           "with the same service-account email as the original HDF5 file.")


SHAP_SAMPLES_DRIVE_ID = "__archive_shap_samples__"
CASE_STUDY_FONT = "Courier New, Courier, monospace"
CASE_STUDY_COLORS = {
    "gnn_tcn": "#1565C0", "gpr": "#C62828",
    "graph_operator": "#2E7D32", "graph_transformer": "#7B1FA2",
    "meshgraphnet": "#E65100", "mlp": "#00838F",
    "tcn_lstm": "#5D4037",
}


@st.cache_data(show_spinner="Downloading SHAP samples from Google Drive...", ttl=3600)
def load_shap_samples(file_id, credentials_json):
    if file_id == "__shap_bundle__":
        sample_path = BUNDLE_DATA_ROOT / "shapley" / "shapley_sample_values.csv"
        if not sample_path.is_file():
            raise FileNotFoundError(f"Missing SHAP samples in model archive: {sample_path}")
        frame = pd.read_csv(sample_path)
    else:
        info = json.loads(credentials_json)
        credentials = service_account.Credentials.from_service_account_info(
            info, scopes=["https://www.googleapis.com/auth/drive.readonly"])
        session = AuthorizedSession(credentials)
        response = session.get(
            f"https://www.googleapis.com/drive/v3/files/{file_id}",
            params={"alt": "media"}, timeout=120)
        response.raise_for_status()
        frame = pd.read_csv(io.BytesIO(response.content))
    required = {
        "fold", "simulation", "model", "output", "feature",
        "input_feature_mean", "input_feature_std", "input_feature_min",
        "input_feature_max", "shapley_value",
    }
    if missing := (required - set(frame.columns)):
        raise ValueError(f"SHAP samples missing columns: {sorted(missing)}")
    frame = frame.rename(columns={"simulation": "simulation_id"})
    frame["fold"] = "fold_" + frame["fold"].astype(str).str.replace(
        r"^fold_", "", regex=True)
    frame["output"] = frame["output"].astype(str)
    for name in ("input_feature_mean", "input_feature_std",
                 "input_feature_min", "input_feature_max", "shapley_value"):
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    return frame


CASE_STUDY_SYMBOLS = {
    "gnn_tcn": "circle", "gpr": "square",
    "graph_operator": "diamond", "graph_transformer": "triangle-up",
    "meshgraphnet": "triangle-down", "mlp": "cross", "tcn_lstm": "x",
}


def case_axis_controls(direction, kind, x_label, y_label):
    """Independent X/Y manual limits, scoped to each case-study plot."""
    scope = f"shap_{direction}_{kind}"
    with st.expander(f"{direction} — {kind} axis range settings", expanded=False):
        manual = st.checkbox("Set custom X and Y axis ranges",
                             key=f"{scope}_manual")
        if not manual:
            st.caption("Automatically determined axis limits.")
            return None
        xc, yc = st.columns(2)
        with xc:
            st.markdown(f"**X axis — {x_label}**")
            xmin = st.number_input("Minimum X", value=0.0, step=0.5,
                                   format="%.5f", key=f"{scope}_xmin")
            xmax = st.number_input("Maximum X", value=20.0, step=0.5,
                                   format="%.5f", key=f"{scope}_xmax")
        with yc:
            st.markdown(f"**Y axis — {y_label}**")
            ymin = st.number_input("Minimum Y", value=0.0, step=0.5,
                                   format="%.5f", key=f"{scope}_ymin")
            ymax = st.number_input("Maximum Y", value=20.0, step=0.5,
                                   format="%.5f", key=f"{scope}_ymax")
        if xmin >= xmax or ymin >= ymax:
            st.error("The axis maximum must be greater than the minimum.")
            return None
        st.caption("Manual limits change only the plot view, not calculations.")
        return ((xmin, xmax), (ymin, ymax))


def case_plot_style(fig, x_title, y_title, title, axis_ranges=None):
    """Reuse comparison-tab publication styling, with optional custom limits."""
    axis_style = dict(
        showgrid=True, gridcolor="#C6C6C6", griddash="dash", gridwidth=1,
        showline=True, mirror=True, linecolor="#222222", linewidth=1.2,
        ticks="outside", ticklen=5, tickcolor="#222222", zeroline=False,
        tickfont={"family": CASE_STUDY_FONT, "size": 14, "color": "#000000"},
        title_font={"family": CASE_STUDY_FONT, "size": 17, "color": "#000000"},
        automargin=True,
    )
    fig.update_layout(
        template="plotly_white", height=650, paper_bgcolor="white",
        plot_bgcolor="white",
        title={"text": title, "x": 0.43, "xanchor": "center",
               "font": {"family": CASE_STUDY_FONT, "color": "#000000", "size": 20}},
        font={"family": CASE_STUDY_FONT, "color": "#000000", "size": 14},
        xaxis_title=x_title, yaxis_title=y_title,
        legend={"orientation": "v", "x": 1.02, "y": 1,
                "xanchor": "left", "yanchor": "top",
                "font": {"family": CASE_STUDY_FONT, "color": "#000000", "size": 12},
                "bgcolor": "rgba(255,255,255,0)"},
        margin={"l": 95, "r": 260, "t": 85, "b": 95},
        hovermode="closest")
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    if axis_ranges is not None:
        fig.update_xaxes(range=list(axis_ranges[0]), autorange=False)
        fig.update_yaxes(range=list(axis_ranges[1]), autorange=False)
    return apply_reference_plot_style(fig)


def _case_study_predictions(base_predictions, heldout_predictions):
    """Supplement split-labeled predictions with missing held-out model cases."""
    keys = ["simulation_id", "model", "fold"]
    columns = keys + ["split", "actual_Ux_mm", "predicted_Ux_mm",
                      "actual_Uy_mm", "predicted_Uy_mm"]

    def normalize(frame, name):
        missing = set(columns) - set(frame.columns)
        if missing:
            raise ValueError(f"{name} predictions missing columns: {sorted(missing)}")
        frame = frame[columns].copy()
        frame["simulation_id"] = frame["simulation_id"].astype(str)
        frame["fold"] = "fold_" + frame["fold"].astype(str).str.replace(
            r"^fold_", "", regex=True)
        frame["split"] = frame["split"].astype(str).str.lower().str.strip()
        if frame.duplicated(keys).any():
            raise ValueError(f"Duplicate {name} prediction records.")
        return frame

    base = normalize(base_predictions, "split-labeled")
    heldout = normalize(heldout_predictions, "held-out")
    heldout = heldout.loc[heldout["split"].eq("test")].copy()
    missing = heldout.merge(base[keys], on=keys, how="left", indicator=True,
                            validate="one_to_one")
    missing = missing.loc[missing["_merge"].eq("left_only"), columns]
    return pd.concat([base, missing], ignore_index=True)


def add_shap_percentages(data):
    """Signed percent of total absolute feature contribution, per explained case."""
    result = data.copy()
    keys = ["simulation_id", "model", "fold", "output"]
    denominator = result.groupby(keys)["shapley_value"].transform(
        lambda values: values.abs().sum(min_count=1))
    result["shapley_percent"] = np.where(
        denominator > 0, 100.0 * result["shapley_value"] / denominator, np.nan)
    return result


def case_comparison_scatter(data, feature, direction, stat, kind, axis_ranges=None):
    """Compare selected simulations using model and fold marker styling."""
    fig = go.Figure()
    subset = data.loc[data["feature"].eq(feature) & data["output"].eq(direction)]
    for (model, fold), rows in subset.groupby(["model", "fold"], sort=True):
        fold_number = int(str(fold).replace("fold_", ""))
        fold_size = 7 + 2 * fold_number
        color = CASE_STUDY_COLORS.get(model, "#333333")
        shape = CASE_STUDY_SYMBOLS.get(model, "circle")
        x = rows[stat].to_numpy(dtype=float)
        case_meta = rows[["simulation_id", "split"]].astype(str).to_numpy()
        if kind == "displacement":
            # Fold shapes are distinct; model identity is retained by color.
            fold_shapes = {1: "circle", 2: "square", 3: "diamond",
                           4: "triangle-up", 5: "triangle-down"}
            fold_shape = fold_shapes.get(fold_number, "circle")
            traces = [("Actual", f"actual_{direction}_mm", fold_shape + "-open"),
                      ("Predicted", f"predicted_{direction}_mm", fold_shape)]
            for title, column, marker in traces:
                y = zero_small_displacements(rows[column].to_numpy(dtype=float))
                fig.add_trace(go.Scatter(
                    x=x, y=y, mode="markers", name=f"{display_model_name(model)} / {fold} / {title}",
                    marker={"symbol": marker, "color": color, "size": fold_size,
                            "line": {"color": color, "width": 1.4}},
                    customdata=case_meta,
                    hovertemplate="Case %{customdata[0]}<br>Split %{customdata[1]}"
                                  "<br>Input %{x:.3g}<br>Displacement %{y:.3g} mm"
                                  "<extra>%{fullData.name}</extra>"))
            ylabel = f"Peak |{direction}| displacement (mm)"
            title = f"Input feature vs actual/predicted |{direction}|"
        else:
            y = rows["shapley_percent"].to_numpy(dtype=float)
            fig.add_trace(go.Scatter(
                x=x, y=y, mode="markers", name=f"{display_model_name(model)} / {fold}",
                marker={"symbol": shape + "-open", "color": color, "size": fold_size,
                        "line": {"color": color, "width": 1.4}},
                customdata=case_meta,
                hovertemplate="Case %{customdata[0]}<br>Split %{customdata[1]}"
                              "<br>Input %{x:.3g}<br>Relative SHAP %{y:.3f}%"
                              "<extra>%{fullData.name}</extra>"))
            ylabel = f"Relative Shapley contribution to |{direction}| (%)"
            title = f"Input feature vs SHAP contribution — |{direction}|"
    if kind != "displacement":
        fig.add_hline(y=0, line_dash="dash", line_color="#505050")
    return case_plot_style(
        fig, f"{feature} ({stat.replace('input_feature_', '')})",
        ylabel, title, axis_ranges=axis_ranges)


def case_comparison_importance(data, direction):
    """Mean absolute Shapley contributions for selected cases, by model."""
    df = data.loc[data["output"].eq(direction)].copy()
    df["abs_shap_pct"] = df["shapley_percent"].abs()
    ranking = df.groupby("feature")["abs_shap_pct"].mean().nlargest(15).index.tolist()
    summary = df.loc[df["feature"].isin(ranking)].groupby(
        ["model", "feature"])["abs_shap_pct"].mean()
    fig = go.Figure()
    for model in sorted(df["model"].unique()):
        values = [float(summary.get((model, feature), 0)) for feature in ranking]
        fig.add_trace(go.Bar(
            x=values, y=ranking, orientation="h", name=display_model_name(model),
            marker_color=CASE_STUDY_COLORS.get(model, "#333333")))
    fig.update_layout(barmode="group", height=750)
    fig.update_yaxes(autorange="reversed")
    return case_plot_style(
        fig, "Mean absolute relative Shapley contribution (%)", "Input feature",
        f"Top 15 features — selected cases — {direction}")


with tab_case_study:
    st.subheader("Case study — SHAP and peak displacement comparisons")
    st.caption("Compare multiple models, folds and simulations together. Only sampled "
               "held-out simulations have saved SHAP values. SHAP values are approximate "
               "and normalized to signed percentages of total absolute contribution "
               "per simulation/model/fold/output. This is NOT a percent of predicted "
               "displacement; node, edge and earthquake inputs use channel summaries.")
    try:
        shap_creds = ""
        shap_id = "__shap_bundle__"
        prediction_id = "__overfitting_bundle__"
    except (KeyError, FileNotFoundError):
        st.error("Missing Google service-account credentials.")
    else:
        if (st.button("Load case-study data", key="load_shap_case")
                or st.session_state.get("shap_case_loaded", False)):
            try:
                shap_data = load_shap_samples(shap_id, shap_creds)
                base_predictions = load_comparison_csv(prediction_id, shap_creds)
                heldout_predictions = load_comparison_csv("__comparison_bundle__", shap_creds)
                predictions = _case_study_predictions(base_predictions, heldout_predictions)
                join = ["simulation_id", "model", "fold"]
                shap_data["simulation_id"] = shap_data["simulation_id"].astype(str)
                columns = join + ["split", "actual_Ux_mm", "predicted_Ux_mm",
                                  "actual_Uy_mm", "predicted_Uy_mm"]
                data = shap_data.merge(
                    predictions[columns], on=join, how="inner",
                    validate="many_to_one")
                if data.empty:
                    raise ValueError("SHAP and prediction datasets have no matching cases.")
                data = add_shap_percentages(data)
                st.session_state["shap_case_loaded"] = True
                st.caption(f"{data.simulation_id.nunique()} explained simulations match "
                           "the prediction database.")
                left, right = st.columns(2)
                model_options = sorted(data["model"].unique())
                fold_options = sorted(data["fold"].unique())
                chosen_models = left.multiselect(
                    "Models", model_options, default=model_options,
                    format_func=display_model_name,
                    key="shap_compare_models")
                chosen_folds = right.multiselect(
                    "Folds", fold_options, default=fold_options,
                    key="shap_compare_folds")
                filtered = data.loc[
                    data["model"].isin(chosen_models) &
                    data["fold"].isin(chosen_folds)].copy()
                if filtered.empty:
                    st.info("Select at least one model and fold.")
                else:
                    feature = st.selectbox(
                        "Input feature", sorted(filtered["feature"].unique()),
                        key="shap_compare_feature")
                    available_cases = sorted(filtered.loc[
                        filtered["feature"].eq(feature), "simulation_id"].unique())
                    chosen_cases = st.multiselect(
                        "Simulations (select one, several, or all)",
                        available_cases, default=available_cases,
                        key="shap_compare_cases")
                    stat = st.selectbox(
                        "Input feature summary (X axis)",
                        ["mean", "min", "max", "std"], key="shap_case_stat")
                    chosen_data = filtered.loc[
                        filtered["simulation_id"].isin(chosen_cases)].copy()
                    if chosen_data.empty:
                        st.info("Select at least one simulation.")
                    else:
                        st.caption("In displacement plots, colors identify models and shapes "
                                   "identify folds; open markers = actual, filled = predicted. "
                                   "SHAP plots retain their existing marker scheme.")
                        overview = chosen_data[
                            columns].drop_duplicates().copy()
                        for col in ("actual_Ux_mm", "predicted_Ux_mm",
                                    "actual_Uy_mm", "predicted_Uy_mm"):
                            overview[col] = zero_small_displacements(overview[col])
                        render_model_table(overview, hide_index=True)
                        ux_tab, uy_tab = st.tabs(["Case study Ux", "Case study Uy"])
                        for direction, panel in (("Ux", ux_tab), ("Uy", uy_tab)):
                            with panel:
                                input_label = f"{feature} ({stat})"
                                limits = case_axis_controls(
                                    direction, "displacement", input_label,
                                    f"Peak |{direction}| displacement (mm)")
                                render_model_plot(case_comparison_scatter(
                                    chosen_data, feature, direction,
                                    "input_feature_" + stat, "displacement", limits),
                                    use_container_width=True,
                                    key=f"shap_compare_disp_{direction}")
                                limits = case_axis_controls(
                                    direction, "contribution", input_label,
                                    "Relative Shapley contribution (%)")
                                render_model_plot(case_comparison_scatter(
                                    chosen_data, feature, direction,
                                    "input_feature_" + stat, "shap", limits),
                                    use_container_width=True,
                                    key=f"shap_compare_phi_{direction}")
                                st.caption("Feature importance uses mean absolute relative SHAP (%) "
                                           "across the selected cases and folds.")
                                render_model_plot(
                                    case_comparison_importance(chosen_data, direction),
                                    use_container_width=True,
                                    key=f"shap_compare_importance_{direction}")
                        st.download_button(
                            "Download selected SHAP cases with predictions",
                            model_table_csv(chosen_data),
                            file_name="selected_shap_comparison.csv",
                            mime="text/csv", key="shap_compare_download")
            except Exception as exc:
                st.error(f"Could not load SHAP comparison: {type(exc).__name__}: {exc}")
                st.caption("Check that both Drive files are shared with "
                           "the Streamlit service account.")


# The new-case workflow will reuse the original feature-only OpenSees generator.
# This first-stage panel verifies that the required source folders are reachable
# before enabling any predictions, avoiding fabricated or placeholder results.
NEW_PREDICTION_DRIVE_FOLDER_ID = st.secrets.get("google_drive", {}).get("new_prediction_parent_folder_id", "")


def drive_list_children(folder_id: str, credentials_json: str) -> list:
    """List all children of a restricted Google Drive folder via service account."""
    info = json.loads(credentials_json)
    credentials = service_account.Credentials.from_service_account_info(
        info, scopes=["https://www.googleapis.com/auth/drive.readonly"]
    )
    session = AuthorizedSession(credentials)
    files = []
    token = None
    while True:
        params = {
            "q": f"'{folder_id}' in parents and trashed = false",
            "fields": "nextPageToken,files(id,name,mimeType,size)",
            "pageSize": 1000,
        }
        if token:
            params["pageToken"] = token
        response = session.get(
            "https://www.googleapis.com/drive/v3/files",
            params=params, timeout=60,
        )
        response.raise_for_status()
        body = response.json()
        files.extend(body.get("files", []))
        token = body.get("nextPageToken")
        if not token:
            break
    return files



@st.cache_data(show_spinner="Loading simulation matrix...", ttl=3600)
def load_new_prediction_matrix(folder_id: str, credentials_json: str) -> pd.DataFrame:
    """Download original input spreadsheet through the existing Drive service account."""
    items = drive_list_children(folder_id, credentials_json)
    matrix = next((item for item in items
                   if item["name"] == "SSI_Simulation_Matrix1(4).xlsx"), None)
    if matrix is None:
        raise FileNotFoundError("SSI_Simulation_Matrix1(4).xlsx not found in prediction folder")
    info = json.loads(credentials_json)
    credentials = service_account.Credentials.from_service_account_info(
        info, scopes=["https://www.googleapis.com/auth/drive.readonly"]
    )
    response = AuthorizedSession(credentials).get(
        f"https://www.googleapis.com/drive/v3/files/{matrix['id']}",
        params={"alt": "media"}, timeout=120,
    )
    response.raise_for_status()
    df = pd.read_excel(io.BytesIO(response.content),
                       sheet_name="Simulation_Matrix", engine="openpyxl")
    df = df.dropna(subset=["Simulation_No"]).copy()
    df["Simulation_No"] = pd.to_numeric(df["Simulation_No"], errors="coerce")
    df = df.dropna(subset=["Simulation_No"])
    df["Simulation_No"] = df["Simulation_No"].astype(int)
    df = df.drop_duplicates(subset=["Simulation_No"])
    if df.empty:
        raise ValueError("No numbered simulations found in the original Excel matrix")
    return df


def input_from_matrix_row(row, column, label, key_prefix, *, positive=False,
                          whole=False):
    """Editable scalar engineering input, initialized from a selected Excel row."""
    value = float(row[column])
    if not np.isfinite(value):
        raise ValueError(f"Missing/invalid matrix input: {column}")
    key = f"{key_prefix}_{column}"
    if whole:
        # Existing simulation reader rounds spans/piles to integers.
        value = max(1, int(round(value)))
        return st.number_input(label, min_value=1, value=value, step=1, key=key)
    opts = {"min_value": 0.000001} if positive else {}
    if positive and value <= 0:
        raise ValueError(f"Expected positive input: {column}")
    return st.number_input(label, value=value, format="%.6f", key=key, **opts)



NEW_PREDICTION_FEATURES = {
    "Peak ground acceleration PGA (g)": "Target PGA (g)",
    "Column height H (m)": "Column height (m)",
    "Column/pile diameter D (m)": "Column/pile diameter (m)",
    "Span length (m)": "Span length (m)",
    "Number of spans (-)": "Number of spans",
    "Number of piles (-)": "Number of piles",
    "Pile spacing (m)": "Pile spacing (m)",
    "Pile embedment length Lp (m)": "Pile embedment (m)",
    "Longitudinal steel ratio pl (%)": "Longitudinal reinforcement (%)",
    "Transverse steel ratio pt (%)": "Transverse reinforcement (%)",
    "Concrete strength fc (MPa)": "Concrete strength (MPa)",
    "Steel yield strength fy (MPa)": "Steel yield strength (MPa)",
    "Angle of incidence (deg)": "Earthquake incidence angle (degrees)",
    "Ground motion time step (s)": "Ground motion time step (s)",
    "node_z_mean_m": "Mean structural node Z (m)",
    "node_z_min_m": "Minimum structural node Z (m)",
    "node_z_max_m": "Maximum structural node Z (m)",
}


def all_model_average(results, required_models=None):
    """Equal-weight average across ML model types, after averaging selected folds."""
    names = sorted(required_models if required_models is not None else results)
    if not names or any(name not in results for name in names):
        raise ValueError("All trained models must have successful predictions")
    means = np.asarray([results[name]["mean_m"] for name in names], dtype=float)
    if means.shape != (len(names), 2) or not np.isfinite(means).all():
        raise ValueError("Invalid trained-model predictions")
    # Per-fold averages allow the new-case scatter to use existing fold markers.
    fold_sets = [set(results[name]["folds"]) for name in names]
    if any(folds != fold_sets[0] for folds in fold_sets):
        raise ValueError("Selected models do not share the same folds")
    by_fold = {}
    for fold in sorted(fold_sets[0]):
        values = []
        for name in names:
            index = results[name]["folds"].index(fold)
            values.append(results[name]["predictions_m"][index])
        by_fold[fold] = np.asarray(values, dtype=float).mean(axis=0).tolist()
    return {"model_count": len(names), "mean_m": means.mean(axis=0).tolist(),
            "by_fold_m": by_fold}


def new_prediction_history_rows(history):
    """Create plot data only from real completed saved-checkpoint predictions."""
    rows = []
    for item in history:
        if not item.get("results"):
            continue
        for model_name, result in item["results"].items():
            for fold, values in zip(result["folds"], result["predictions_m"]):
                row = {
                    "Run": item["run"],
                    "Source simulation": item["source_simulation"],
                    "Model": model_name, "Fold": fold,
                    "Ux (mm)": 1000.0 * float(values[0]),
                    "Uy (mm)": 1000.0 * float(values[1]),
                }
                row.update(item.get("input_features", {}))
                row.update(item.get("graph_features", {}))
                rows.append(row)
        if set(item["results"]) == set(models):
            average = all_model_average(item["results"], sorted(models))
            for fold, values in average["by_fold_m"].items():
                row = {"Run": item["run"],
                       "Source simulation": item["source_simulation"],
                       "Model": "All-model average", "Fold": fold,
                       "Ux (mm)": 1000.0 * float(values[0]),
                       "Uy (mm)": 1000.0 * float(values[1])}
                row.update(item.get("input_features", {}))
                row.update(item.get("graph_features", {}))
                rows.append(row)
    return pd.DataFrame(rows)


def new_prediction_trend(data, feature, direction, model_filter, fold_filter,
                         runs_filter, ranges, x_axis_label=None):
    selected = data.loc[
        data["Model"].isin(model_filter)
        & data["Fold"].isin(fold_filter)
        & data["Run"].isin(runs_filter)
    ].copy()
    fig = go.Figure()
    fold_symbols = {1: "circle", 2: "square", 3: "diamond",
                    4: "triangle-up", 5: "triangle-down"}
    for (model_name, fold), part in selected.groupby(["Model", "Fold"], sort=True):
        fold_number = int(str(fold).replace("fold_", ""))
        fig.add_trace(go.Scatter(
            x=pd.to_numeric(part[feature], errors="coerce"),
            y=zero_small_displacements(
                pd.to_numeric(part[f"{direction} (mm)"], errors="coerce")),
            mode="markers", name=f"{display_model_name(model_name)} / {fold}",
            marker={
                "symbol": fold_symbols.get(fold_number, "circle"),
                "size": 8 + 2 * fold_number,
                "color": "#111111" if model_name == "All-model average" else CASE_STUDY_COLORS.get(model_name, "#333333"),
                "line": {"color": "#222222", "width": 0.6},
            },
            customdata=part[["Run", "Source simulation"]].astype(str).to_numpy(),
            hovertemplate="Run %{customdata[0]}<br>Starting matrix row %{customdata[1]}"
                          "<br>Input %{x:.3g}<br>Prediction %{y:.3g} mm"
                          "<extra>%{fullData.name}</extra>",
        ))
    label = (x_axis_label or "").strip() or NEW_PREDICTION_FEATURES.get(feature, feature)
    return case_plot_style(fig, label, f"Predicted peak |{direction}| (mm)",
                           f"Predicted |{direction}| vs {label}", ranges)


with tab_new_prediction:
    st.subheader("New SSI response prediction")
    st.markdown("### Select and customize a new simulation")
    st.write(
        "Choose an original Excel matrix row as a starting template, then modify "
        "any engineering inputs. Edited values are for a new proposed case; "
        "the original Excel workbook is not changed."
    )
    if st.button("Load simulation matrix", key="newpred_load"):
        st.session_state["newpred_loaded"] = True
    if st.session_state.get("newpred_loaded", False):
        try:
            matrix_df = load_new_prediction_matrix(
                NEW_PREDICTION_DRIVE_FOLDER_ID,
                st.secrets["google_service_account_json"],
            )
            options = matrix_df["Simulation_No"].tolist()
            st.caption(f"{len(options):,} matrix rows available")
            if st.button("Choose a random matrix row", key="newpred_random"):
                st.session_state["newpred_case"] = int(np.random.default_rng().choice(options))
            if st.session_state.get("newpred_case") not in options:
                st.session_state["newpred_case"] = options[0]
            selected_id = st.selectbox(
                "Starting simulation row", options,
                key="newpred_case",
                format_func=lambda x: f"Simulation {x}",
            )
            row = matrix_df.loc[matrix_df["Simulation_No"].eq(selected_id)].iloc[0]
            prefix = f"newpred_edit_{selected_id}"
            edited = {"Simulation_No": int(selected_id)}
            left, right = st.columns(2)
            with left:
                st.markdown("**Structural geometry and configuration**")
                geometry = [
                    ("Column height H (m)", "Column height H (m)", True, False),
                    ("Column/pile diameter D (m)", "Column/pile diameter D (m)", True, False),
                    ("Number of spans", "Number of spans (-)", True, True),
                    ("Span length (m)", "Span length (m)", True, False),
                    ("Number of piles", "Number of piles (-)", True, True),
                    ("Pile spacing (m)", "Pile spacing (m)", True, False),
                    ("Pile embedment length Lp (m)", "Pile embedment length Lp (m)", True, False),
                ]
                for label, column, positive, whole in geometry:
                    edited[column] = input_from_matrix_row(
                        row, column, label, prefix, positive=positive, whole=whole)
                edited["Number of bents (-)"] = int(edited["Number of spans (-)"]) + 1
                st.caption(f"Calculated number of bents: {edited['Number of bents (-)']}")
                st.markdown("**Concrete and steel**")
                materials = [
                    ("Longitudinal reinforcement ratio (%)", "Longitudinal steel ratio pl (%)"),
                    ("Transverse reinforcement ratio (%)", "Transverse steel ratio pt (%)"),
                    ("Concrete strength fc (MPa)", "Concrete strength fc (MPa)"),
                    ("Steel yield strength fy (MPa)", "Steel yield strength fy (MPa)"),
                ]
                for label, column in materials:
                    edited[column] = input_from_matrix_row(
                        row, column, label, prefix, positive=True)
            with right:
                st.markdown("**Soil and earthquake selection**")
                edited["Soil Profile (based on SPT-N)"] = st.text_input(
                    "Soil profile (existing profile filename/stem)",
                    value=str(row["Soil Profile (based on SPT-N)"]),
                    key=f"{prefix}_soil")
                edited["EQ"] = st.text_input(
                    "Earthquake record (existing record identifier)",
                    value=str(row["EQ"]),
                    key=f"{prefix}_eq")
                st.caption(
                    "Soil profile and earthquake identifiers must match the files "
                    "in the connected Google Drive folders."
                )
                st.markdown("**Earthquake loading properties**")
                edited["Peak ground acceleration PGA (g)"] = input_from_matrix_row(
                    row, "Peak ground acceleration PGA (g)",
                    "Target PGA (g)", prefix, positive=True)
                edited["Ground motion time step (s)"] = input_from_matrix_row(
                    row, "Ground motion time step (s)",
                    "Ground-motion time step (s)", prefix, positive=True)
                edited["Angle of incidence (deg)"] = input_from_matrix_row(
                    row, "Angle of incidence (deg)",
                    "Incidence angle (degrees)", prefix)

            st.markdown("### Generate features and predict displacement")
            active_models = sorted(models)
            st.caption(f"Using all {len(active_models)} trained ML models for the overall average.")
            active_folds = st.selectbox(
                "Folds to predict",
                ["5-fold ensemble", "fold_1", "fold_2", "fold_3", "fold_4", "fold_5"],
                key="new_case_folds_select")
            st.caption(
                "The original OpenSees code constructs the structure and its "
                "input graph only. Dynamic analysis and ML training are not run.")
            if st.button("Generate Features & Predict Displacement",
                         type="primary", key="new_case_predict_button"):
                if not active_models:
                    st.error("Select at least one trained ML model.")
                else:
                    try:
                        from new_case_engine import build_new_case
                        with st.spinner("Building OpenSees input graph and running trained checkpoints..."):
                            input_file, new_case_id, temp_owner, graph_stats = build_new_case(
                                edited, int(selected_id),
                                NEW_PREDICTION_DRIVE_FOLDER_ID,
                                st.secrets["google_service_account_json"],
                                Path(__file__).resolve().parent,
                            )
                            try:
                                case_results = {}
                                for name in active_models:
                                    case_results[name] = predict_folds(
                                        input_file, new_case_id, root, name,
                                        fold=None if active_folds == "5-fold ensemble"
                                        else active_folds)
                            finally:
                                temp_owner.cleanup()
                        stored = st.session_state.setdefault("new_case_history", [])
                        run_number = 1 + max((int(x.get("run", 0)) for x in stored),
                                             default=0)
                        stored.append({
                            "run": run_number,
                            "source_simulation": int(selected_id),
                            "input_features": dict(edited),
                            "graph_features": graph_stats,
                            "results": case_results,
                        })
                        st.success(
                            f"Prediction run {run_number} completed and automatically "
                            "added to the cumulative comparison plots below.")
                        preview = []
                        for model_name, result in case_results.items():
                            preview.append({
                                "Model": model_name,
                                "Ux (mm)": 1000.0 * result["mean_m"][0],
                                "Uy (mm)": 1000.0 * result["mean_m"][1],
                                "Fold SD Ux (mm)": 1000.0 * result["fold_std_m"][0],
                                "Fold SD Uy (mm)": 1000.0 * result["fold_std_m"][1],
                            })
                        combined = all_model_average(case_results, active_models)
                        avg_ux, avg_uy = combined["mean_m"]
                        st.markdown("#### Average prediction across all ML models")
                        kx, ky = st.columns(2)
                        kx.metric("All-model average |Ux| (mm)", f"{1000 * avg_ux:.3f}")
                        ky.metric("All-model average |Uy| (mm)", f"{1000 * avg_uy:.3f}")
                        preview.append({
                            "Model": "All-model average",
                            "Ux (mm)": 1000 * avg_ux, "Uy (mm)": 1000 * avg_uy,
                            "Fold SD Ux (mm)": np.nan, "Fold SD Uy (mm)": np.nan,
                        })
                        render_model_table(pd.DataFrame(preview), hide_index=True,
                                     use_container_width=True)
                        st.caption("Each selected predictor type is shown with its own held-out estimate. "
                                   "For a five-fold ensemble, each model is averaged over its "
                                   "five folds first. This is not a calibrated confidence interval.")
                    except Exception as exc:
                        st.error(f"New-case prediction failed: {type(exc).__name__}: {exc}")

            with st.expander("Parametric study — sweep one input parameter", expanded=False):
                st.write(
                    "Vary one parameter across a specified range while keeping "
                    "all other currently edited inputs fixed. Each successful "
                    "case is automatically added to cumulative displacement plots.")
                sweep_options = {
                    key: label for key, label in NEW_PREDICTION_FEATURES.items()
                    if key in edited and isinstance(edited[key], (int, float))
                    and not isinstance(edited[key], bool)
                }
                sweep_key = st.selectbox(
                    "Parameter to vary", list(sweep_options),
                    format_func=lambda name: sweep_options[name],
                    key="new_case_sweep_feature")
                current_value = float(edited[sweep_key])
                sweep_is_integer = sweep_key in (
                    "Number of spans (-)", "Number of piles (-)")
                sweep_defaults = st.session_state.get("new_case_sweep_last_feature")
                if sweep_defaults != sweep_key:
                    st.session_state["new_case_sweep_min"] = current_value
                    st.session_state["new_case_sweep_max"] = current_value + (
                        2.0 if sweep_is_integer else max(0.2 * abs(current_value), 0.1))
                    st.session_state["new_case_sweep_step"] = (
                        1.0 if sweep_is_integer else max(0.1 * abs(current_value), 0.05))
                    st.session_state["new_case_sweep_last_feature"] = sweep_key
                sweep_left, sweep_mid, sweep_right = st.columns(3)
                with sweep_left:
                    sweep_min = st.number_input(
                        "Minimum value", format="%.6f",
                        key="new_case_sweep_min")
                with sweep_mid:
                    sweep_max = st.number_input(
                        "Maximum value", format="%.6f",
                        key="new_case_sweep_max")
                with sweep_right:
                    sweep_step = st.number_input(
                        "Interval (step)", min_value=0.000001, format="%.6f",
                        key="new_case_sweep_step")
                sweep_values = []
                sweep_problem = None
                if sweep_max < sweep_min:
                    sweep_problem = "Maximum value must be greater than or equal to minimum."
                elif sweep_step <= 0:
                    sweep_problem = "Step must be positive."
                else:
                    count = int(np.floor(
                        (sweep_max - sweep_min) / sweep_step + 1e-9)) + 1
                    if count > 12:
                        sweep_problem = (
                            f"Your range would create {count} cases. "
                            "Use a larger interval or a smaller range (maximum 12 per batch).")
                    elif count < 2:
                        sweep_problem = "Choose a range and interval that produce at least two cases."
                    else:
                        sweep_values = [
                            round(sweep_min + i * sweep_step, 8)
                            for i in range(count)
                        ]
                        if sweep_is_integer and any(
                                abs(value - round(value)) > 1e-7
                                for value in sweep_values):
                            sweep_problem = (
                                "This parameter requires whole-number minimum and interval.")
                        elif any(value <= 0 for value in sweep_values) and sweep_key not in (
                                "Angle of incidence (deg)",):
                            sweep_problem = "The selected parameter requires positive values."
                        elif (sweep_key == "Angle of incidence (deg)"
                              and any(not 0 <= value <= 360 for value in sweep_values)):
                            sweep_problem = "Incidence angle must remain between 0 and 360 degrees."
                if sweep_problem:
                    st.warning(sweep_problem)
                else:
                    st.caption(
                        f"{len(sweep_values)} cases: "
                        + ", ".join(f"{value:g}" for value in sweep_values)
                        + f" {sweep_options[sweep_key]}. All other input values remain unchanged.")
                    if sweep_key == "Pile embedment length Lp (m)" and any(
                            value <= float(edited["Column height H (m)"])
                            for value in sweep_values):
                        sweep_problem = (
                            "Pile embedment length must exceed the current column height.")
                        st.warning(sweep_problem)
                if st.button(
                        f"Generate features and predict {len(sweep_values)} sweep cases",
                        key="new_case_run_parametric",
                        disabled=bool(sweep_problem) or not sweep_values,
                        type="primary"):
                    from new_case_engine import build_new_case
                    progress = st.progress(0.0)
                    progress_detail = st.empty()
                    sweep_summary = []
                    for sweep_idx, sweep_value in enumerate(sweep_values):
                        progress_detail.info(
                            f"Case {sweep_idx + 1}/{len(sweep_values)} — "
                            f"{sweep_options[sweep_key]} = {sweep_value:g}")
                        sweep_inputs = dict(edited)
                        sweep_inputs[sweep_key] = (
                            int(round(sweep_value)) if sweep_is_integer else float(sweep_value))
                        if sweep_key == "Number of spans (-)":
                            sweep_inputs["Number of bents (-)"] = (
                                int(sweep_inputs[sweep_key]) + 1)
                        try:
                            input_file, new_case_id, temp_owner, graph_stats = build_new_case(
                                sweep_inputs, int(selected_id),
                                NEW_PREDICTION_DRIVE_FOLDER_ID,
                                st.secrets["google_service_account_json"],
                                Path(__file__).resolve().parent)
                            try:
                                case_results = {}
                                for name in active_models:
                                    case_results[name] = predict_folds(
                                        input_file, new_case_id, root, name,
                                        fold=None if active_folds == "5-fold ensemble"
                                        else active_folds)
                            finally:
                                temp_owner.cleanup()
                            stored = st.session_state.setdefault("new_case_history", [])
                            run_number = 1 + max(
                                (int(x.get("run", 0)) for x in stored), default=0)
                            stored.append({
                                "run": run_number,
                                "source_simulation": int(selected_id),
                                "input_features": sweep_inputs,
                                "graph_features": graph_stats,
                                "results": case_results,
                            })
                            averaged = all_model_average(case_results, active_models)["mean_m"]
                            sweep_summary.append({
                                "Parameter": sweep_options[sweep_key],
                                "Input value": sweep_value,
                                "Run": run_number,
                                "Average Ux (mm)": 1000.0 * averaged[0],
                                "Average Uy (mm)": 1000.0 * averaged[1],
                                "Status": "Predicted",
                            })
                        except Exception as exc:
                            sweep_summary.append({
                                "Parameter": sweep_options[sweep_key],
                                "Input value": sweep_value,
                                "Run": None,
                                "Average Ux (mm)": None,
                                "Average Uy (mm)": None,
                                "Status": f"Failed: {type(exc).__name__}: {exc}",
                            })
                        progress.progress((sweep_idx + 1) / len(sweep_values))
                    successes = sum(row["Status"] == "Predicted" for row in sweep_summary)
                    progress_detail.success(
                        f"Parametric study finished: {successes}/{len(sweep_values)} "
                        "cases predicted and added to the cumulative plot.")
                    render_model_table(pd.DataFrame(sweep_summary),
                                 hide_index=True, use_container_width=True)
                    if successes < len(sweep_values):
                        st.warning(
                            "Some cases failed validation or feature generation; "
                            "successful cases remain in the history below.")
                    st.session_state["new_case_trend_input"] = sweep_key

            st.markdown("**Customized simulation inputs**")
            render_model_table(
                pd.DataFrame(
                    [{"Parameter": name, "Value": value}
                     for name, value in edited.items() if name != "Simulation_No"]
                ),
                hide_index=True, use_container_width=True,
            )
            st.download_button(
                "Download customized input parameters (JSON)",
                data=json.dumps({
                    "source_simulation": int(selected_id),
                    "edited_matrix_parameters": edited,
                    "note": "New case; not an OpenSees dynamic result or an ML prediction",
                }, indent=2),
                file_name=f"new_ssi_case_from_simulation_{selected_id}.json",
                mime="application/json", key="newpred_download_inputs",
            )
            st.info(
                "These edited values are ready to be passed to the original "
                "simulation-matrix reader and feature-only OpenSees builder. "
                "The actual feature-generation and prediction execution is "
                "not enabled yet; no prediction is being claimed."
            )
        except Exception as exc:
            st.error(f"Could not prepare editable matrix row: {type(exc).__name__}: {exc}")


    st.markdown("### Cumulative predictions and input-response trends")
    history = st.session_state.get("new_case_history", [])
    st.caption(
        f"{len(history)} successful prediction runs in this session. "
        "Every new successful prediction is automatically added; previous "
        "points are not replaced.")
    history_table = new_prediction_history_rows(history)
    if not history_table.empty:
        render_model_table(history_table, hide_index=True, use_container_width=True)
        feature_choices = [
            key for key in NEW_PREDICTION_FEATURES
            if key in history_table.columns
            and pd.to_numeric(history_table[key], errors="coerce").notna().any()
        ]
        fcol, mcol, foldcol = st.columns(3)
        with fcol:
            x_key = st.selectbox(
                "Input feature for X axis", feature_choices,
                format_func=lambda key: NEW_PREDICTION_FEATURES[key],
                key="new_case_trend_input")
        with mcol:
            model_options = sorted(history_table["Model"].unique())
            chosen_models = st.multiselect(
                "Models to plot", model_options, default=model_options,
                format_func=display_model_name,
                key="new_case_trend_models")
        with foldcol:
            fold_options = sorted(history_table["Fold"].unique())
            chosen_folds = st.multiselect(
                "Folds to plot", fold_options, default=fold_options,
                key="new_case_trend_folds")
        custom_x_label = st.text_input(
            "Custom X-axis label (optional)",
            value="",
            placeholder=NEW_PREDICTION_FEATURES.get(x_key, x_key),
            help="Leave blank to use the selected engineering feature name. "
                 "Changes the displayed X-axis label, not the plotted data.",
            key="new_case_custom_x_axis_label")
        run_options = sorted(history_table["Run"].unique().tolist())
        chosen_runs = st.multiselect(
            "Simulation runs to plot", run_options, default=run_options,
            key="new_case_trend_runs")
        with st.expander("Custom X/Y axis limits", expanded=False):
            manual = st.checkbox("Set manual axis ranges", key="new_case_axes_manual")
            limits = None
            if manual:
                left_axis, right_axis = st.columns(2)
                with left_axis:
                    xmin = st.number_input("X minimum", value=0.0, key="new_case_xmin")
                    xmax = st.number_input("X maximum", value=10.0, key="new_case_xmax")
                with right_axis:
                    ymin = st.number_input("Y minimum (mm)", value=0.0,
                                            key="new_case_ymin")
                    ymax = st.number_input("Y maximum (mm)", value=10.0,
                                            key="new_case_ymax")
                if xmax > xmin and ymax > ymin:
                    limits = ((xmin, xmax), (ymin, ymax))
                else:
                    st.warning("Maximum limits must exceed minimum limits.")
        if (chosen_models and chosen_folds and chosen_runs and
                (not manual or limits is not None)):
            ux_tab_new, uy_tab_new = st.tabs([
                "Predicted Ux vs input", "Predicted Uy vs input"])
            for direction, panel in (("Ux", ux_tab_new), ("Uy", uy_tab_new)):
                with panel:
                    render_model_plot(
                        new_prediction_trend(
                            history_table, x_key, direction,
                            chosen_models, chosen_folds, chosen_runs, limits,
                            x_axis_label=custom_x_label),
                        use_container_width=True,
                        key=f"new_case_trend_plot_{direction}")
        st.download_button(
            "Download all predicted cases (CSV)",
            model_table_csv(history_table),
            file_name="new_ssi_predictions.csv", mime="text/csv",
            key="new_case_history_csv")
        st.download_button(
            "Save cumulative history (JSON)",
            json.dumps(history, indent=2),
            file_name="new_ssi_prediction_history.json",
            mime="application/json", key="new_case_history_json")
        if st.button("Clear prediction history", key="new_case_clear_history"):
            st.session_state["new_case_history"] = []
            st.rerun()
    uploaded_history = st.file_uploader(
        "Restore earlier prediction history (JSON backup)", type=["json"],
        key="new_case_history_uploader")
    if uploaded_history is not None and st.button(
            "Restore history", key="new_case_restore_history"):
        try:
            candidate = json.loads(uploaded_history.getvalue().decode("utf-8"))
            if (not isinstance(candidate, list) or
                    any(not isinstance(record, dict)
                        or not {"run", "source_simulation", "input_features",
                                "results"}.issubset(record)
                        for record in candidate)):
                raise ValueError("File does not contain saved new-case prediction history")
            st.session_state["new_case_history"] = candidate
            st.rerun()
        except Exception as exc:
            st.error(f"Could not restore history: {exc}")
    st.caption(
        "Prediction history remains available during the active Streamlit session. "
        "Download JSON and restore it after closing or refreshing the app. "
        "Points represent checkpoint inference, not OpenSees dynamic results.")

    st.markdown("#### ML model input features")
    st.caption(
        "Counts are based on the deployed training/inference feature definitions. "
        "Feature channels are not the same as user-entered parameters; node and edge "
        "values are generated from the OpenSees model."
    )
    f1, f2, f3 = st.columns(3)
    f1.metric("Engineering/global parameters", "19")
    f2.metric("Graph feature channels", "15")
    f3.metric("Earthquake feature channels", "67")
    render_model_table(pd.DataFrame([
        {"Input category": "Structural geometry and layout",
         "Number": 7, "Includes": "Lengths, diameters, spans and pile geometry"},
        {"Input category": "Concrete and steel properties",
         "Number": 3, "Includes": "Reinforcement and material strengths"},
        {"Input category": "Soil properties and layering",
         "Number": 5, "Includes": "Soil-layer count and weighted soil properties"},
        {"Input category": "Ground-motion setup",
         "Number": 4, "Includes": "Target PGA, incidence direction and time step"},
        {"Input category": "Structural graph: nodes",
         "Number": 6, "Includes": "Coordinates and node/topology indicators"},
        {"Input category": "Structural graph: edges",
         "Number": 9, "Includes": "Element length, connectivity and element type"},
        {"Input category": "Earthquake: whole-record descriptors",
         "Number": 47, "Includes": "PGA, RMS, Arias, FFT, Prony frequency/damping and duration"},
        {"Input category": "Earthquake: window descriptor channels",
         "Number": 20, "Includes": "Amplitude, energy and frequency measures per time window"},
    ]), hide_index=True, use_container_width=True)
    st.info(
        "**Neural ML models:** 101 feature channels overall, with earthquake "
        "window channels evaluated across 24 ordered windows (480 values). "
        "**GPR:** 606 flattened input values, including node/edge statistics "
        "and all earthquake windows. These are two representations of the "
        "same underlying engineering inputs, not 606 manual inputs."
    )
    st.write(
        "Prepare a new simulation-matrix row, generate the OpenSees model in "
        "feature-only mode, and use saved checkpoints to predict peak |Ux| and |Uy|. "
        "No dynamic analysis or retraining is required."
    )
    st.caption(
        "Setup stage: verify the required Google Drive source files. "
        "New-case inference will be enabled after original feature generation "
        "and HDF5 compatibility are validated."
    )
    if st.button("Check prediction input folders", type="primary",
                 key="new_prediction_check_folders"):
        try:
            credentials_json = st.secrets["google_service_account_json"]
            children = drive_list_children(
                NEW_PREDICTION_DRIVE_FOLDER_ID, credentials_json
            )
            found = {item["name"]: item for item in children}
            required = ["SSI_Simulation_Matrix1(4).xlsx", "EQs", "soil_profiles"]
            rows = []
            for name in required:
                item = found.get(name)
                expected_folder = name in ("EQs", "soil_profiles")
                valid_type = item is not None and (
                    (item.get("mimeType") == "application/vnd.google-apps.folder")
                    if expected_folder else
                    (item.get("mimeType") != "application/vnd.google-apps.folder")
                )
                rows.append({"Required input": name,
                             "Status": "Found" if valid_type else "Missing or wrong type"})
            render_model_table(pd.DataFrame(rows), hide_index=True)
            for name in ("EQs", "soil_profiles"):
                folder = found.get(name)
                if folder and folder.get("mimeType") == "application/vnd.google-apps.folder":
                    contents = drive_list_children(folder["id"], credentials_json)
                    st.write(f"{name}: {len(contents)} immediate entries found")
            if all(row["Status"] == "Found" for row in rows):
                st.success("Input matrix and both source folders are accessible.")
            else:
                st.warning("Verify filenames, folder structure, and inherited Viewer access.")
        except Exception as exc:
            st.error(f"Google Drive access check failed: {type(exc).__name__}: {exc}")


with tab_about:
    st.header("About the ML surrogate and its inputs")
    st.write(
        "This application predicts the maximum absolute horizontal displacement "
        "at the first response-recorder node in the X and Y directions (Ux, Uy). "
        "The 15 predictor choices use engineering information from "
        "a bridge–soil OpenSees model and derived earthquake descriptors."
    )
    st.caption(
        "Counts below refer to input feature channels, not the number of independent "
        "parameters a user must type. Some values are automatically computed."
    )

    st.subheader("Engineering and structural inputs — 34 channels")
    with st.expander("Structural geometry and layout — 7", expanded=True):
        st.write(
            "Describes the physical size and arrangement of the bridge and pile foundation: "
            "column height and diameter; number and length of spans; number of piles, "
            "pile spacing, and pile embedment length. These dimensions determine "
            "the structural configuration generated by OpenSees."
        )
    with st.expander("Concrete and steel properties — 3"):
        st.write(
            "Describes column reinforcement percentage, concrete compressive strength "
            "and steel yield strength. These values influence structural stiffness "
            "and resistance. Other OpenSees material definitions may be used to "
            "build the model, but are not separate global ML feature channels."
        )
    with st.expander("Soil properties and layering — 5"):
        st.write(
            "Describes the number of soil layers and thickness-weighted summaries "
            "of soil unit weight (gamma), friction angle (phi), undrained shear "
            "strength (su), and shear modulus (G). Layer-by-layer soil properties "
            "are also involved in generating the OpenSees structure and its topology; "
            "the ML global vector uses these five summaries."
        )
    with st.expander("Ground-motion setup — 4"):
        st.write(
            "Specifies the target peak ground acceleration (PGA), the sine and cosine "
            "of the earthquake incidence angle (its two directional components), "
            "and the acceleration sampling time step. The selected earthquake "
            "record is scaled and projected along global X and Y before "
            "earthquake descriptors are extracted."
        )
    with st.expander("OpenSees nodal/graph channels — 6"):
        st.write(
            "The generated structural graph stores three-dimensional nodal "
            "coordinates (x, y, z), graph degree (how many directed element "
            "connections a node has), a pile/column-node indicator, and a "
            "pile-bottom-node indicator. Each of the six values is a channel "
            "repeated for the relevant nodes, not six values for the entire bridge."
        )
    with st.expander("OpenSees element/edge channels — 9"):
        st.write(
            "For each directed structural connection, the graph stores element "
            "length, the number of nodes connected by its parent element, and "
            "seven one-hot element-type indicators: dispBeamColumn, "
            "elasticBeamColumn, zeroLength, twoNodeLink, forceBeamColumn, "
            "SSPbrick, or other. Thus the nine channels repeat across edges."
        )

    st.subheader("Earthquake descriptors — 67 channels")
    with st.expander("Whole-record earthquake descriptors — 47", expanded=True):
        st.write(
            "These summarize the complete two-component ground-acceleration "
            "record, rather than passing every acceleration sample directly "
            "to the trained model. For each horizontal direction (X and Y), "
            "22 descriptors are calculated:"
        )
        st.markdown(
            "- **Motion amplitude and cumulative intensity (4 per direction):** "
            "PGA, root-mean-square acceleration (RMS), Arias intensity, "
            "and cumulative absolute velocity (CAV).\n"
            "- **Strong-motion duration (2):** D5–95 and D5–75 energy-duration measures.\n"
            "- **Fourier frequency content (7):** dominant frequency, spectral "
            "centroid, bandwidth, and relative spectral energy in four "
            "frequency bands (0–1, 1–3, 3–6, and above 6 Hz).\n"
            "- **Prony-based descriptors (9):** for up to three identified "
            "components, frequency, damping ratio, and relative amplitude."
        )
        st.write(
            "The remaining three descriptors are correlation between the "
            "X and Y accelerations, the sampling time step, and record duration. "
            "**Count: 22 × 2 + 3 = 47.**"
        )
        st.caption(
            "Prony damping ratios describe damped components estimated from the "
            "ground-motion signal; they are not independently specified "
            "structural damping ratios."
        )
    with st.expander("Earthquake time-window descriptors — 20", expanded=True):
        st.write(
            "The acceleration history is divided into **24 ordered time windows**. "
            "In every window, 10 quantities are computed separately for X and Y:"
        )
        st.markdown(
            "- **Amplitude (3 per direction):** RMS acceleration, peak absolute "
            "acceleration, and mean absolute acceleration.\n"
            "- **Energy (1):** Arias energy for that window.\n"
            "- **Frequency content (6):** dominant frequency, FFT spectral "
            "centroid, and spectral-energy fractions in four frequency bands "
            "(0–1, 1–3, 3–6, and above 6 Hz)."
        )
        st.write(
            "**Count: 10 per direction × 2 directions = 20 channels per window.** "
            "With 24 windows, the model processes **24 × 20 = 480 ordered "
            "earthquake-window values**. The time order helps represent "
            "how ground-motion intensity and frequency content evolve."
        )

    st.subheader("How feature counts differ between model families")
    render_model_static_table(pd.DataFrame([
        {"Representation": "Neural surrogate models",
         "Inputs": "19 global + 6 node + 9 edge + 47 record + 20 window channels",
         "Count": "101 feature channels"},
        {"Representation": "Earthquake window sequence",
         "Inputs": "24 windows × 20 descriptors",
         "Count": "480 ordered values"},
        {"Representation": "Gaussian Process Regression (GPR)",
         "Inputs": "66 global/record + 24 node statistics + 36 edge statistics + 480 window values",
         "Count": "606 scalar values"},
    ]))
    st.caption(
        "GPR turns each node/edge channel into four summary statistics "
        "(mean, standard deviation, minimum and maximum). The neural models "
        "instead retain graph and time-window structures. The input counts "
        "describe different representations of the same bridge and earthquake case."
    )
    st.info(
        "New-case prediction requires constructing the same OpenSees input graph "
        "and earthquake features used during training. Predicted Ux/Uy are "
        "surrogate estimates, not independently measured or simulated responses."
    )



with tab_journal:
    try:
        import importlib
        import journal_comparison
        importlib.invalidate_caches()
        journal_comparison = importlib.reload(journal_comparison)
        journal_comparison.render_journal_comparison(BUNDLE_DATA_ROOT, display_model_name, render_model_plot, zero_small_displacements, metric_values)
    except Exception as exc:
        st.error(f"Journal comparison tab could not be loaded: {type(exc).__name__}: {exc}")

with tab_knowledge:
    st.caption('Enable the graph to explore simulations, predictions, and available explanations.')
    if st.checkbox('Enable knowledge graph', key='knowledge_graph_enabled'):
        try:
            import kg_visualization
            kg_visualization.render_knowledge_graph(
                BUNDLE_DATA_ROOT, display_model_name, render_model_plot,
                load_input_database=lambda: download_drive_database(
                    st.secrets['google_drive']['file_id'], credentials_json))
        except Exception as exc:
            st.error(f"Knowledge graph tab could not be loaded: {type(exc).__name__}: {exc}")
