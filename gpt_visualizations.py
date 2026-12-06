"""Visualization utilities for Skan Skeleton and SkelSeq objects.

The functions in this module use Skan's ``(row, column)`` coordinate order
internally and convert it to Matplotlib's ``(x, y)`` order when plotting.
Interactive Matplotlib viewers require an interactive notebook backend such as
``%matplotlib widget``.
"""

# =============================================================================
# Imports
# =============================================================================

import __main__
import copy
from collections import OrderedDict

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.widgets import Button, CheckButtons, Slider
from scipy.sparse import csr_matrix


# =============================================================================
# Skeleton and path comparison viewers
# =============================================================================


def compare_skeleton_paths(
    skel1,
    skel2,
    paths1,
    paths2=None,
    mode="side-by-side",
    alpha=0.35,
    line_width=1,
    highlight_width=3,
):
    """Plot two skeletons while highlighting selected paths.

    Paths are paired positionally for coloring and legend labels; this function
    does not calculate correspondence.

    Parameters
    ----------
    skel1, skel2
        Two 2D Skan-like Skeleton objects providing ``n_paths``,
        ``skeleton_image``, and ``path_coordinates(path_index)``.
    paths1
        One path index or a sequence of path indices to highlight in ``skel1``.
    paths2
        One path index or a sequence to highlight in ``skel2``. If ``None``,
        ``paths1`` is reused.
    mode : {"side-by-side", "overlay"}
        Whether to use two axes or draw both skeletons on one axis.
    alpha
        Opacity of the unselected skeleton paths.
    line_width
        Width of unselected paths, in points.
    highlight_width
        Width of selected paths, in points.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure.
    axes : numpy.ndarray
        Two axes in side-by-side mode, or a one-element array in overlay mode.
    """
    def normalize_indices(indices):
        if np.isscalar(indices):
            return [int(indices)]
        return np.asarray(indices, dtype=int).ravel().tolist()

    paths1 = normalize_indices(paths1)
    paths2 = paths1 if paths2 is None else normalize_indices(paths2)

    # Matching is positional:
    # paths1[0] matches paths2[0], etc.
    n_colors = max(len(paths1), len(paths2))
    cmap = plt.colormaps["tab10"]
    colors = [cmap(i % cmap.N) for i in range(n_colors)]

    def draw_skeleton(ax, skel, selected, linestyle="-"):
        # Complete skeleton in gray
        for i in range(skel.n_paths):
            coordinates = skel.path_coordinates(i)
            ax.plot(
                coordinates[:, 1],
                coordinates[:, 0],
                color="0.6",
                alpha=alpha,
                linewidth=line_width
            )

        # Highlighted paths
        for position, path_index in enumerate(selected):
            coordinates = skel.path_coordinates(path_index)
            ax.plot(
                coordinates[:, 1],
                coordinates[:, 0],
                color=colors[position],
                linewidth=highlight_width,
                linestyle=linestyle
            )

    height = max(
        skel1.skeleton_image.shape[0],
        skel2.skeleton_image.shape[0]
    )
    width = max(
        skel1.skeleton_image.shape[1],
        skel2.skeleton_image.shape[1]
    )

    if mode == "side-by-side":
        fig, axes = plt.subplots(
            1, 2,
            figsize=(14, 7),
            sharex=True,
            sharey=True
        )

        draw_skeleton(axes[0], skel1, paths1)
        draw_skeleton(axes[1], skel2, paths2)

        axes[0].set_title("Skeleton 1")
        axes[1].set_title("Skeleton 2")

    elif mode == "overlay":
        fig, ax = plt.subplots(figsize=(8, 8))
        axes = np.array([ax])

        draw_skeleton(ax, skel1, paths1, linestyle="-")
        draw_skeleton(ax, skel2, paths2, linestyle="--")

        ax.set_title("Skeleton comparison")

    else:
        raise ValueError("mode must be 'side-by-side' or 'overlay'")

    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlim(-0.5, width - 0.5)
        ax.set_ylim(height - 0.5, -0.5)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    # Legend showing positional path matches
    legend_items = []

    for i, color in enumerate(colors):
        path1 = paths1[i] if i < len(paths1) else "—"
        path2 = paths2[i] if i < len(paths2) else "—"

        legend_items.append(
            Line2D(
                [0], [0],
                color=color,
                linewidth=highlight_width,
                label=f"Skeleton 1 path {path1} ↔ Skeleton 2 path {path2}"
            )
        )

    fig.legend(
        handles=legend_items,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2
    )

    plt.tight_layout()
    plt.show()

    return fig, axes



    

# -----------------------------------------------------------------------------
# Directional path-correspondence browser
# -----------------------------------------------------------------------------

def browse_path_relations(
    skel1,
    skel2,
    M1,
    M2,
    figsize=(10, 4.5),
    base_color="0.65",
    source_color="tab:blue",
    outgoing_color="tab:orange",
    incoming_color="tab:green",
    reciprocal_color="tab:purple",
    base_width=1,
    highlight_width=4,
):
    """Interactively inspect directional relationships between two skeletons.

    M1[i, j] != 0 means:
        Skeleton 1 path i -> Skeleton 2 path j

    M2[j, i] != 0 means:
        Skeleton 2 path j -> Skeleton 1 path i

    Colors
    ------
    Blue:
        Selected path.
    Purple:
        Reciprocal relationship.
    Orange:
        Selected path -> target path only.
    Dashed green:
        Target path -> selected path only.

    Parameters
    ----------
    skel1, skel2
        Two 2D Skan-like Skeleton objects providing ``n_paths``,
        ``skeleton_image``, and ``path_coordinates(path_index)``.
    M1
        Array of shape ``(skel1.n_paths, skel2.n_paths)``. Nonzero entry
        ``M1[i, j]`` records a directed relationship from path ``i`` to ``j``.
    M2
        Array of shape ``(skel2.n_paths, skel1.n_paths)``. Nonzero entry
        ``M2[j, i]`` records the reverse directed relationship.
    figsize
        Matplotlib figure size in inches.
    base_color, source_color, outgoing_color, incoming_color, reciprocal_color
        Colors used for unselected paths and each relationship category.
    base_width, highlight_width
        Line widths for ordinary and highlighted paths, in points.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The two-panel figure.
    axes : numpy.ndarray
        The two Matplotlib axes, ordered as skeleton 1 and skeleton 2.
    controls : ipywidgets.VBox
        Notebook controls for choosing the source skeleton and path.
    """

    M1 = np.asarray(M1)
    M2 = np.asarray(M2)

    n1 = skel1.n_paths
    n2 = skel2.n_paths

    if M1.shape != (n1, n2):
        raise ValueError(
            f"M1 has shape {M1.shape}; expected {(n1, n2)}"
        )

    if M2.shape != (n2, n1):
        raise ValueError(
            f"M2 has shape {M2.shape}; expected {(n2, n1)}"
        )

    fig, axes = plt.subplots(
        1, 2,
        figsize=figsize,
        sharex=True,
        sharey=True
    )

    def draw_skeleton(ax, skel):
        lines = []

        for path_index in range(skel.n_paths):
            coordinates = skel.path_coordinates(path_index)

            line, = ax.plot(
                coordinates[:, 1],
                coordinates[:, 0],
                color=base_color,
                alpha=0.55,
                linewidth=base_width,
                solid_capstyle="round"
            )

            lines.append(line)

        return lines

    lines1 = draw_skeleton(axes[0], skel1)
    lines2 = draw_skeleton(axes[1], skel2)

    height = max(
        skel1.skeleton_image.shape[0],
        skel2.skeleton_image.shape[0]
    )
    width = max(
        skel1.skeleton_image.shape[1],
        skel2.skeleton_image.shape[1]
    )

    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlim(-0.5, width - 0.5)
        ax.set_ylim(height - 0.5, -0.5)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    selection_selector = widgets.ToggleButtons(
        options=[
            ("Select from Skeleton 1", "select_1"),
            ("Select from Skeleton 2", "select_2")
        ],
        description="Selection:"
    )

    path_selector = widgets.SelectionSlider(
        options=list(range(n1)),
        value=0,
        description="Path:",
        continuous_update=False,
        readout=True
    )

    status = widgets.HTML()

    def reset_lines(lines):
        for line in lines:
            line.set_color(base_color)
            line.set_alpha(0.55)
            line.set_linewidth(base_width)
            line.set_linestyle("-")
            line.set_zorder(1)

    def highlight_source(line):
        line.set_color(source_color)
        line.set_alpha(1)
        line.set_linewidth(highlight_width)
        line.set_linestyle("-")
        line.set_zorder(4)

    def highlight_target(line, relationship):
        if relationship == "reciprocal":
            color = reciprocal_color
            linestyle = "-"

        elif relationship == "outgoing":
            color = outgoing_color
            linestyle = "-"

        else:  # incoming
            color = incoming_color
            linestyle = "-"

        line.set_color(color)
        line.set_alpha(1)
        line.set_linewidth(highlight_width)
        line.set_linestyle(linestyle)
        line.set_zorder(3)

    def update_plot(change=None):
        reset_lines(lines1)
        reset_lines(lines2)

        source_index = path_selector.value

        if selection_selector.value == "select_1":
            highlight_source(lines1[source_index])

            # Relations relative to the selected Skeleton 1 path
            outgoing = M1[source_index, :] != 0
            incoming = M2[:, source_index] != 0

            target_lines = lines2

            axes[0].set_title(
                f"Skeleton 1 — selected path {source_index}",
                color=source_color
            )

            outgoing_text = "Skeleton 1 → Skeleton 2"
            incoming_text = "Skeleton 2 → Skeleton 1"

        else:
            highlight_source(lines2[source_index])

            # Relations relative to the selected Skeleton 2 path
            outgoing = M2[source_index, :] != 0
            incoming = M1[:, source_index] != 0

            target_lines = lines1

            axes[1].set_title(
                f"Skeleton 2 — selected path {source_index}",
                color=source_color
            )

            outgoing_text = "Skeleton 2 → Skeleton 1"
            incoming_text = "Skeleton 1 → Skeleton 2"

        reciprocal = outgoing & incoming
        outgoing_only = outgoing & ~incoming
        incoming_only = incoming & ~outgoing

        reciprocal_indices = np.flatnonzero(reciprocal)
        outgoing_indices = np.flatnonzero(outgoing_only)
        incoming_indices = np.flatnonzero(incoming_only)
        connected_indices = np.flatnonzero(outgoing | incoming)

        for index in reciprocal_indices:
            highlight_target(
                target_lines[index],
                relationship="reciprocal"
            )

        for index in outgoing_indices:
            highlight_target(
                target_lines[index],
                relationship="outgoing"
            )

        for index in incoming_indices:
            highlight_target(
                target_lines[index],
                relationship="incoming"
            )

        if selection_selector.value == "select_1":
            axes[1].set_title(
                f"Skeleton 2 — connected paths "
                f"{connected_indices.tolist()}"
            )
        else:
            axes[0].set_title(
                f"Skeleton 1 — connected paths "
                f"{connected_indices.tolist()}"
            )

        status.value = (
            f"<b>Selected path: {source_index}</b><br>"
            f"Reciprocal: {reciprocal_indices.tolist()}<br>"
            f"Outgoing only ({outgoing_text}): "
            f"{outgoing_indices.tolist()}<br>"
            f"Incoming only ({incoming_text}): "
            f"{incoming_indices.tolist()}"
        )

        fig.canvas.draw_idle()

    def change_selected_skeleton(change):
        if selection_selector.value == "select_1":
            path_selector.options = list(range(n1))
        else:
            path_selector.options = list(range(n2))

        path_selector.value = 0
        update_plot()

    path_selector.observe(update_plot, names="value")
    selection_selector.observe(
        change_selected_skeleton,
        names="value"
    )

    # Scroll upward to zoom in.
    # Scrolling downward does not zoom out.
    def scroll_zoom(event):
        if event.inaxes not in tuple(axes):
            return

        if event.xdata is None or event.ydata is None:
            return

        if event.button != "up":
            return

        scale = 0.8

        x_limits = np.asarray(event.inaxes.get_xlim())
        y_limits = np.asarray(event.inaxes.get_ylim())

        event.inaxes.set_xlim(
            event.xdata + (x_limits - event.xdata) * scale
        )
        event.inaxes.set_ylim(
            event.ydata + (y_limits - event.ydata) * scale
        )

        fig.canvas.draw_idle()

    #fig.canvas.mpl_connect("scroll_event", scroll_zoom)

    legend_items = [
        Line2D(
            [0], [0],
            color=source_color,
            linewidth=highlight_width,
            label="Selected path"
        ),
        Line2D(
            [0], [0],
            color=reciprocal_color,
            linewidth=highlight_width,
            label="Reciprocal"
        ),
        Line2D(
            [0], [0],
            color=outgoing_color,
            linewidth=highlight_width,
            label="Selected → target"
        ),
        Line2D(
            [0], [0],
            color=incoming_color,
            linewidth=highlight_width,
            linestyle="-",
            label="Target → selected"
        )
    ]

    fig.legend(
        handles=legend_items,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.02)
    )

    controls = widgets.VBox([
        selection_selector,
        path_selector,
        status
    ])

    update_plot()

    display(controls)

    plt.tight_layout(rect=(0, 0.08, 1, 1))
    plt.show()

    return fig, axes, controls
# -----------------------------------------------------------------------------
# Point-pairing viewer: where did each point of a path go in the next frame?
# -----------------------------------------------------------------------------

def visualize_frechet_pairing_simple(
    skel1,
    skel2,
    path=0,
    correspondence=None,
    figsize=(13, 6.5),
    faint_alpha=0.35,
    pick_radius=15,
):
    """Click a path in skel1 and see how its points were paired to skel2.

    Shows the stored point correspondence, i.e. exactly what
    ``SkelSeq.trace_point`` follows from one frame to the next.

    Left panel: the whole skel1 skeleton. Click a path to select it (pan/zoom
    must be switched off). The selected path is blue; the skel2 path(s) its
    points were matched to are drawn in orange, in place, and the current
    pair is marked in red.

    Right panel: a close-up of the pairing. The skel2 paths are shifted beside
    the selected path so the matching lines can be seen. A good match gives
    roughly parallel lines; lines that cross over each other mean the match
    is reversed or scrambled. Red crosses are points with no match (lost).
    White circles mark index 0 of each path, i.e. its stored direction.

    Controls
    --------
    Path slider, or click a path on the left. "[" and "]" step through paths.
    Pair slider, or "," and "." to step through matched points one at a time.
    Keys only work after clicking on the figure once so it has focus.

    Parameters
    ----------
    skel1, skel2
        Consecutive skeletons, e.g. ``skelsq.seq[k]`` and ``skelsq.seq[k + 1]``.
    path
        skel1 path to show first.
    correspondence
        Optional ``{(path, index): (path, index)}`` dict from skel1 to skel2.
        Defaults to ``skel1.point_correspondence``. Pass
        ``correspond_all_points(skel1, skel2)`` to see a freshly computed match
        instead of the stored one.
    figsize
        Figure size in inches.
    faint_alpha
        Opacity of the matching lines in the close-up.
    pick_radius
        How close a click must be to a path, in screen pixels.

    Returns
    -------
    fig, (ax_net, ax_pair), (path_slider, pair_slider)
        Keep the returned tuple assigned so the controls stay responsive.

    Notes
    -----
    Needs an interactive backend such as ``%matplotlib widget``.
    """
    if correspondence is None:
        correspondence = getattr(skel1, "point_correspondence", None)
    if not hasattr(correspondence, "get"):
        raise ValueError(
            "skel1 has no point correspondence. Run "
            "skelsq.generate_skeleton_point_correspondences() first, or pass "
            "correspondence=correspond_all_points(skel1, skel2). The last "
            "frame of a SkelSeq has none, so skel1 cannot be the final frame."
        )

    paths1 = [np.asarray(skel1.path_coordinates(p), dtype=float)
              for p in range(skel1.n_paths)]
    paths2 = [np.asarray(skel2.path_coordinates(q), dtype=float)
              for q in range(skel2.n_paths)]
    if not paths1:
        raise ValueError("skel1 has no paths")
    n_paths = len(paths1)

    def as_target(value):
        # (path, index) in skel2, or None for missing / (-1, -1) / junk
        if value is None:
            return None
        array = np.asarray(value)
        if array.ndim == 0 or array.size != 2:
            return None
        q, j = (int(v) for v in array.ravel())
        return (q, j) if q >= 0 and j >= 0 else None

    # Read the whole correspondence once.
    # matches[p] = [(i, q, j), ...]: point i of skel1 path p -> point j of skel2 path q
    # lost[p] = [i, ...]: points of path p with no match
    matches, lost = [], []
    out_of_range = 0
    for p, coords in enumerate(paths1):
        found, missing = [], []
        for i in range(len(coords)):
            target = as_target(correspondence.get((p, i)))
            if target is None:
                missing.append(i)
            elif target[0] >= len(paths2) or target[1] >= len(paths2[target[0]]):
                out_of_range += 1
                missing.append(i)
            else:
                found.append((i, *target))
        matches.append(found)
        lost.append(missing)
    if out_of_range:
        raise ValueError(
            f"{out_of_range} matches point to paths or points that do not exist "
            "in skel2. skel2 must be the frame right after skel1 (the frame the "
            "correspondence was built against)."
        )

    def xy(rc):
        # skan (row, col) -> matplotlib (x, y)
        return np.asarray(rc)[..., ::-1]

    fig, (ax_net, ax_pair) = plt.subplots(1, 2, figsize=figsize)
    fig.subplots_adjust(left=0.03, right=0.98, top=0.88, bottom=0.2, wspace=0.06)

    # ---------------------------------------------------------- left panel
    ax_net.add_collection(LineCollection(
        [xy(c) for c in paths1], colors="0.7", linewidths=1, zorder=1))
    net_targets = LineCollection(
        [], colors="tab:orange", linewidths=2.5, linestyles="--", zorder=2)
    ax_net.add_collection(net_targets)
    net_selected, = ax_net.plot([], [], color="tab:blue", linewidth=3, zorder=3)
    net_pair, = ax_net.plot([], [], "-o", color="crimson", linewidth=1.5,
                            markersize=5, zorder=4)

    shapes = [s.skeleton_image.shape[:2] for s in (skel1, skel2)
              if getattr(s, "skeleton_image", None) is not None]
    if shapes:
        height = max(s[0] for s in shapes)
        width = max(s[1] for s in shapes)
    else:
        every = np.concatenate(paths1 + paths2)
        height, width = every.max(axis=0) + 1
    ax_net.set_xlim(-0.5, width - 0.5)
    ax_net.set_ylim(height - 0.5, -0.5)
    ax_net.set_aspect("equal", adjustable="box")
    ax_net.set_xticks([])
    ax_net.set_yticks([])

    # ---------------------------------------------------------- right panel
    connectors = LineCollection([], colors="0.3", linewidths=0.8,
                                alpha=faint_alpha, zorder=1)
    ax_pair.add_collection(connectors)
    pair_targets = LineCollection([], colors="tab:orange", linewidths=2, zorder=2)
    ax_pair.add_collection(pair_targets)
    pair_path, = ax_pair.plot([], [], color="tab:blue", linewidth=2, zorder=2)
    lost_marks, = ax_pair.plot([], [], "x", color="red", markersize=6,
                               markeredgewidth=1.5, linestyle="none", zorder=3)
    start_marks, = ax_pair.plot([], [], "o", markerfacecolor="white",
                                markeredgecolor="black", markersize=6,
                                linestyle="none", zorder=4)
    highlight, = ax_pair.plot([], [], "-o", color="crimson", linewidth=2.5,
                              markersize=7, zorder=5)
    info = ax_pair.text(
        0.5, 0.01, "", transform=ax_pair.transAxes, ha="center", va="bottom",
        fontsize=9, bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"),
    )
    ax_pair.set_aspect("equal", adjustable="box")
    ax_pair.axis("off")

    fig.legend(
        handles=[
            Line2D([], [], color="tab:blue", linewidth=2.5, label="skel1 path"),
            Line2D([], [], color="tab:orange", linewidth=2.5,
                   label="matched skel2 path(s)"),
            Line2D([], [], color="0.3", linewidth=1, label="point matches"),
            Line2D([], [], color="crimson", marker="o", linewidth=2,
                   label="current pair"),
            Line2D([], [], color="red", marker="x", linestyle="none",
                   label="lost (no match)"),
            Line2D([], [], marker="o", markerfacecolor="white",
                   markeredgecolor="black", linestyle="none",
                   label="path start (index 0)"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, 0.1), ncol=6, fontsize=8,
        frameon=False,
    )
    fig.text(0.5, 0.01,
             "Click a path on the left (pan/zoom off)  ·  ',' '.' step pairs  ·  "
             "'[' ']' step paths  (click the figure once for keys to work)",
             ha="center", fontsize=8, color="0.4")

    # ---------------------------------------------------------- controls
    path_slider = Slider(
        fig.add_axes([0.08, 0.05, 0.34, 0.03]), "Path",
        0, max(n_paths - 1, 1), valinit=int(np.clip(path, 0, n_paths - 1)),
        valstep=1, valfmt="%d",
    )
    if n_paths == 1:
        path_slider.set_active(False)
    # The number of pairs changes with the path, so this slider runs from 0 to 1
    # and is mapped onto the current path's pairs.
    pair_slider = Slider(
        fig.add_axes([0.58, 0.05, 0.34, 0.03]), "Pair", 0, 1, valinit=0,
    )

    state = {"path": None, "k": 0, "shift": np.zeros(2)}
    path_labels = []  # text labels in the close-up, replaced on every path change

    def label(rc, text, color):
        path_labels.append(ax_pair.text(
            rc[1], rc[0], text, color=color, fontsize=8, ha="left", va="bottom",
            zorder=6, bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1),
        ))

    def show_pair():
        p, k, found = state["path"], state["k"], matches[state["path"]]
        if not found:
            highlight.set_data([], [])
            net_pair.set_data([], [])
            info.set_text("No matched points: this path vanishes in skel2.")
            pair_slider.valtext.set_text("–")
        else:
            i, q, j = found[k]
            a = paths1[p][i]
            b = paths2[q][j]
            b_shifted = b + state["shift"]
            highlight.set_data([a[1], b_shifted[1]], [a[0], b_shifted[0]])
            net_pair.set_data([a[1], b[1]], [a[0], b[0]])
            info.set_text(
                f"Pair {k + 1}/{len(found)}:  skel1 ({p}, {i})  →  skel2 ({q}, {j})"
                f"   moved {np.linalg.norm(b - a):.1f} px"
            )
            pair_slider.valtext.set_text(f"{k + 1}/{len(found)}")
        fig.canvas.draw_idle()

    def select_path(p):
        p = int(np.clip(p, 0, n_paths - 1))
        coords, found, missing = paths1[p], matches[p], lost[p]
        targets = sorted({q for _, q, _ in found})

        net_selected.set_data(coords[:, 1], coords[:, 0])
        net_targets.set_segments([xy(paths2[q]) for q in targets])
        ax_net.set_title(f"skel1: path {p} selected (click another path)")

        # Shift the skel2 paths beside the selected path, across whichever
        # direction the pair is thinner in, so matching lines are visible.
        if targets:
            target_coords = np.concatenate([paths2[q] for q in targets])
            both = np.vstack([coords, target_coords])
            extent = np.ptp(both, axis=0)               # (rows, cols)
            gap = 0.25 * extent.max() + 10
            if extent[1] >= extent[0]:                  # wide: put skel2 below
                shift = np.array([
                    coords[:, 0].max() + gap - target_coords[:, 0].min(),
                    coords[:, 1].mean() - target_coords[:, 1].mean(),
                ])
            else:                                       # tall: put skel2 to the right
                shift = np.array([
                    coords[:, 0].mean() - target_coords[:, 0].mean(),
                    coords[:, 1].max() + gap - target_coords[:, 1].min(),
                ])
        else:
            shift = np.zeros(2)
        state.update(path=p, k=0, shift=shift)

        pair_path.set_data(coords[:, 1], coords[:, 0])
        pair_targets.set_segments([xy(paths2[q] + shift) for q in targets])
        connectors.set_segments([
            [xy(coords[i]), xy(paths2[q][j] + shift)] for i, q, j in found
        ])
        lost_marks.set_data(coords[missing, 1], coords[missing, 0])
        starts = np.array([coords[0]] + [paths2[q][0] + shift for q in targets])
        start_marks.set_data(starts[:, 1], starts[:, 0])

        for text in path_labels:
            text.remove()
        path_labels.clear()
        label(coords[len(coords) // 2], f"skel1 path {p}", "tab:blue")
        for q in targets:
            shifted = paths2[q] + shift
            label(shifted[len(shifted) // 2], f"skel2 path {q}", "darkorange")

        drawn = np.vstack([coords] + [paths2[q] + shift for q in targets])
        pad = 0.06 * np.ptp(drawn, axis=0).max() + 5
        ax_pair.set_xlim(drawn[:, 1].min() - pad, drawn[:, 1].max() + pad)
        ax_pair.set_ylim(drawn[:, 0].max() + pad, drawn[:, 0].min() - pad)

        moved = [np.linalg.norm(paths2[q][j] - coords[i]) for i, q, j in found]
        title = (f"skel1 path {p}  →  skel2 path{'' if len(targets) == 1 else 's'} "
                 f"{targets if targets else 'none'}\n"
                 f"{len(found)} of {len(coords)} points matched, {len(missing)} lost")
        if moved:
            title += f", median move {np.median(moved):.1f} px"
        ax_pair.set_title(title, fontsize=10)

        pair_slider.eventson = False
        pair_slider.set_val(0)
        pair_slider.eventson = True
        pair_slider.set_active(len(found) > 1)
        show_pair()

    def on_path_slider(value):
        if int(value) != state["path"]:
            select_path(int(value))

    def on_pair_slider(value):
        found = matches[state["path"]]
        k = int(round(value * (len(found) - 1))) if len(found) > 1 else 0
        if k != state["k"]:
            state["k"] = k
        show_pair()

    def on_click(event):
        if event.inaxes is not ax_net or event.button != 1 or event.xdata is None:
            return
        toolbar = getattr(fig.canvas, "toolbar", None)
        if str(getattr(toolbar, "mode", "")):
            return  # pan/zoom is active; leave the click to the toolbar
        point = np.array([event.ydata, event.xdata])
        best_path, best_dist = None, np.inf
        for p, coords in enumerate(paths1):
            d = np.min(np.hypot(*(coords - point).T))
            if d < best_dist:
                best_path, best_dist = p, d
        # pick_radius is in screen pixels; convert to data units at the current zoom
        x_lo, x_hi = ax_net.get_xlim()
        per_pixel = abs(x_hi - x_lo) / max(ax_net.get_window_extent().width, 1)
        if best_dist <= pick_radius * per_pixel:
            path_slider.set_val(best_path)

    def on_key(event):
        found = matches[state["path"]]
        if event.key in (",", ".") and len(found) > 1:
            k = int(np.clip(state["k"] + (1 if event.key == "." else -1),
                            0, len(found) - 1))
            pair_slider.set_val(k / (len(found) - 1))
        elif event.key in ("[", "]") and n_paths > 1:
            step = 1 if event.key == "]" else -1
            path_slider.set_val(int(np.clip(state["path"] + step, 0, n_paths - 1)))

    path_slider.on_changed(on_path_slider)
    pair_slider.on_changed(on_pair_slider)
    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    # Keep widgets and callbacks alive even if only the figure is kept.
    fig._frechet_pairing_controls = (path_slider, pair_slider, on_click, on_key)

    select_path(path_slider.val)
    plt.show()
    return fig, (ax_net, ax_pair), (path_slider, pair_slider)









# -----------------------------------------------------------------------------
# Single-skeleton measurement viewer
# -----------------------------------------------------------------------------

def visualize_skeleton_intensity(skel, measurement="intensity"):
    """Color a single skeleton by pointwise intensity or radial values.

    Each line segment receives the average measurement of its two endpoints.

    Parameters
    ----------
    skel
        A 2D Skan-like Skeleton providing ``n_paths``, ``path_coordinates``,
        ``intensity_map``, and ``radial_map``. Measurement maps use
        ``(path_index, point_index)`` keys.
    measurement : {"intensity", "radial"}
        Measurement map used to color the skeleton.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure.
    ax : matplotlib.axes.Axes
        The skeleton axes.
    """
    segments = []
    intensities = []

    for path_index in range(skel.n_paths):
        coordinates = skel.path_coordinates(path_index)

        for point_index in range(len(coordinates) - 1):
            start = coordinates[point_index]
            end = coordinates[point_index + 1]

            if measurement == "intensity":
                intensity_start = skel.intensity_map[(path_index, point_index)]
                intensity_end = skel.intensity_map[(path_index, point_index + 1)]
            elif measurement == "radial":
                intensity_start = skel.radial_map[(path_index, point_index)]
                intensity_end = skel.radial_map[(path_index, point_index + 1)]

            # Convert (row, column) to (x, y).
            segments.append([
                (start[1], start[0]),
                (end[1], end[0]),
            ])

            intensities.append((intensity_start + intensity_end) / 2)

    collection = LineCollection(
        segments,
        cmap="viridis",
        linewidths=3,
    )
    collection.set_array(np.asarray(intensities))

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.add_collection(collection)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.invert_yaxis()

    ax.set_title("Skeleton intensity")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

    fig.colorbar(collection, ax=ax, label=measurement)

    plt.show()

    return fig, ax


# -----------------------------------------------------------------------------
# Tracked-point sequence viewer
# -----------------------------------------------------------------------------

def visualize_skelseq_points(
    skelseq,
    points,
    show_image=False,
    figsize=(10, 8),
    markersize=8,
):
    """Display tracked points, a frame slider, and a source-image checkbox.

    Tracking is delegated entirely to ``skelseq.trace_point(point)``, called
    once per starting point. A missing dictionary key, ``None``, ``-1``, or
    ``(-1, -1)`` hides that point for the corresponding frame.

    Skeletons must be 2D, with source images in the same pixel coordinates.
    Grayscale backgrounds are contrast-scaled separately for each frame.
    Point colors and plot limits remain fixed when the frame changes.

    Parameters
    ----------
    skelseq
        A SkelSeq providing ``seq`` and ``trace_point``. Every skeleton in
        ``seq`` must provide ``n_paths``, ``skeleton_image``, and
        ``path_coordinates``; ``source_image`` is optional.
    points
        Iterable of ``(path_index, point_index)`` pairs on ``skelseq.seq[0]``.
    show_image
        Initial state of the source-image checkbox.
    figsize
        Matplotlib figure size in inches.
    markersize
        Diameter of each tracked-point marker, in points.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure.
    ax : matplotlib.axes.Axes
        The skeleton axes.
    slider : matplotlib.widgets.Slider
        Integer-valued frame selector.
    image_checkbox : matplotlib.widgets.CheckButtons
        Checkbox controlling the source-image background.

    Notes
    -----
    In Jupyter, enable an interactive Matplotlib backend such as
    ``%matplotlib widget`` before calling.
    """
    skeletons = skelseq.seq
    if isinstance(points, (set, frozenset)):
        points = sorted(points)
    points = [tuple(point) for point in points]
    n_frames = len(skeletons)

    if n_frames == 0:
        raise ValueError("skelseq.seq must contain at least one skeleton")
    if not points:
        raise ValueError("Provide at least one starting point")
    if any(skel.skeleton_image.ndim != 2 for skel in skeletons):
        raise ValueError("This viewer supports 2D skeletons only")

    # Use the existing tracker; do not recalculate tracks during slider moves.
    tracks = [skelseq.trace_point(point) for point in points]

    # Assign each starting point a permanent color.
    if len(points) <= 20:
        cmap = plt.get_cmap("tab10" if len(points) <= 10 else "tab20")
        colors = cmap(np.arange(len(points)))
    else:
        colors = plt.get_cmap("hsv")(
            np.linspace(0, 1, len(points), endpoint=False)
        )

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.08, right=0.76, bottom=0.16, top=0.92)

    # Reuse these artists rather than clearing and rebuilding the axes.
    background = ax.imshow(
        np.zeros((1, 1)), cmap="gray", origin="upper",
        interpolation="nearest", visible=False, zorder=0,
    )
    skeleton_lines = LineCollection([], colors="0.4", linewidths=1, zorder=1)
    ax.add_collection(skeleton_lines)

    markers = []
    for point, color in zip(points, colors):
        marker, = ax.plot(
            [], [], "o", color=color, markersize=markersize,
            markeredgecolor="black", markeredgewidth=0.7,
            label=str(point), zorder=3,
        )
        markers.append(marker)

    ax.legend(
        title="Starting (path, index)", loc="upper left",
        bbox_to_anchor=(1.02, 1), borderaxespad=0,
    )

    # Row/column coordinates become y/x, with row zero at the top.
    height = max(skel.skeleton_image.shape[0] for skel in skeletons)
    width = max(skel.skeleton_image.shape[1] for skel in skeletons)
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

    slider_ax = fig.add_axes([0.15, 0.06, 0.56, 0.035])
    slider = Slider(
        slider_ax, "Frame", 0, max(1, n_frames - 1),
        valinit=0, valstep=1, valfmt="%d",
    )
    if n_frames == 1:
        slider.set_active(False)

    checkbox_ax = fig.add_axes([0.79, 0.045, 0.20, 0.065])
    image_checkbox = CheckButtons(checkbox_ax, ["Source image"], [show_image])

    def update(_=None):
        frame = int(np.clip(slider.val, 0, n_frames - 1))
        skel = skeletons[frame]

        # Draw the current skeleton's paths as a single collection.
        paths = [skel.path_coordinates(p) for p in range(skel.n_paths)]
        skeleton_lines.set_segments([path[:, ::-1] for path in paths])

        image = getattr(skel, "source_image", None)
        image_requested = image_checkbox.get_status()[0]
        image_visible = image_requested and image is not None
        background.set_visible(image_visible)
        skeleton_lines.set_color("deepskyblue" if image_visible else "0.4")

        if image_visible:
            background.set_data(image)
            image_height, image_width = image.shape[:2]
            background.set_extent(
                (-0.5, image_width - 0.5, image_height - 0.5, -0.5)
            )
            if image.ndim == 2:
                background.autoscale()

        visible_count = 0
        for start_point, track, marker in zip(points, tracks, markers):
            # Allow trackers that omit frame zero from their output.
            point = track.get(frame, start_point if frame == 0 else None)
            missing = (
                point is None
                or np.array_equal(point, -1)
                or np.array_equal(point, (-1, -1))
            )
            marker.set_visible(not missing)
            if missing:
                continue

            path_index, point_index = point
            if not 0 <= path_index < skel.n_paths:
                raise ValueError(
                    f"Track starting at {start_point}, frame {frame}: "
                    f"invalid path index {path_index}"
                )
            if not 0 <= point_index < len(paths[path_index]):
                raise ValueError(
                    f"Track starting at {start_point}, frame {frame}: "
                    f"invalid point index {point_index} on path {path_index}"
                )

            row, column = paths[path_index][point_index]
            marker.set_data([column], [row])
            visible_count += 1

        title = (
            f"Frame {frame} / {n_frames - 1} "
            f"— {visible_count}/{len(points)} points visible"
        )
        if image_requested and image is None:
            title += " — no source image"
        ax.set_title(title)
        fig.canvas.draw_idle()

    slider.on_changed(update)
    image_checkbox.on_clicked(update)

    # Matplotlib controls need live references to remain responsive.
    fig._skelseq_controls = (slider, image_checkbox)
    update()
    plt.show()
    return fig, ax, slider, image_checkbox




# =============================================================================
# Archived earlier SkelSeq measurement viewer (non-executing reference)
# =============================================================================

'''
def visualize_skelseq_intensity(
    skelseq,
    initial_measurement="intensity",
    figsize=(10, 8),
    linewidth=2,
    intensity_cmap="inferno",
    radial_cmap="viridis",
    intensity_limits=None,
    radial_limits=None,
    show_source_image=False,
    source_cmap="gray",
    source_alpha=0.65,
    source_limits=None,
    frames_per_second=5,
    loop=False,
    autoplay=False,
    cache_size=8,
):
    """View a SkelSeq's intensity and radial maps frame by frame.

    Each skeleton in ``skelseq.seq`` must provide ``intensity_map`` and
    ``radial_map``. Both maps are expected to use ``(path, point_index)`` keys,
    matching the indices accepted by ``skeleton.path_coordinates(path)``.

    Measurements at adjacent points are averaged to color the line segment
    between them. Missing or non-finite measurements are drawn transparently.
    Each mode uses one color scale across the entire sequence so that colors
    are comparable between frames. If requested, each skeleton's
    ``source_image`` is shown beneath the colored skeleton.

    In Jupyter, enable an interactive Matplotlib backend first, for example::

        %matplotlib widget

    Returns
    -------
    fig, ax, frame_slider, display_options, play_button
        The figure, plotting axes, and interactive controls.
    """
    skeletons = skelseq.seq
    n_frames = len(skeletons)

    if n_frames == 0:
        raise ValueError("skelseq.seq must contain at least one skeleton")
    if initial_measurement not in ("intensity", "radial"):
        raise ValueError(
            "initial_measurement must be 'intensity' or 'radial'"
        )
    if frames_per_second <= 0:
        raise ValueError("frames_per_second must be greater than zero")
    if cache_size < 1:
        raise ValueError("cache_size must be at least 1")
    if not 0 <= source_alpha <= 1:
        raise ValueError("source_alpha must be between 0 and 1")
    if source_limits is not None:
        source_vmin, source_vmax = source_limits
        if (
            not np.isfinite(source_vmin)
            or not np.isfinite(source_vmax)
            or source_vmin >= source_vmax
        ):
            raise ValueError(
                "source_limits must contain finite values with vmin < vmax"
            )

    for frame, skel in enumerate(skeletons):
        if not hasattr(skel, "intensity_map"):
            raise AttributeError(
                f"Skeleton at frame {frame} has no intensity_map"
            )
        if not hasattr(skel, "radial_map"):
            raise AttributeError(
                f"Skeleton at frame {frame} has no radial_map"
            )

    def map_values(measurement_map):
        if hasattr(measurement_map, "values"):
            values = measurement_map.values()
        else:
            values = np.asarray(measurement_map).ravel()

        for value in values:
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                yield value

    def sequence_limits(attribute, supplied_limits):
        if supplied_limits is not None:
            vmin, vmax = supplied_limits
            if not np.isfinite(vmin) or not np.isfinite(vmax):
                raise ValueError(f"{attribute} limits must be finite")
            if vmin >= vmax:
                raise ValueError(
                    f"{attribute} limits must satisfy vmin < vmax"
                )
            return float(vmin), float(vmax)

        vmin = np.inf
        vmax = -np.inf

        for skel in skeletons:
            for value in map_values(getattr(skel, attribute)):
                vmin = min(vmin, value)
                vmax = max(vmax, value)

        if not np.isfinite(vmin):
            raise ValueError(f"No finite values found in any {attribute}")

        # Normalize requires a nonzero range. Keep a constant-valued sequence
        # visible by adding a small, symmetric margin.
        if vmin == vmax:
            margin = 0.5 if vmin == 0 else abs(vmin) * 0.01
            vmin -= margin
            vmax += margin

        return vmin, vmax

    limits = {
        "intensity": sequence_limits("intensity_map", intensity_limits),
        "radial": sequence_limits("radial_map", radial_limits),
    }
    norms = {
        mode: Normalize(vmin=vmin, vmax=vmax)
        for mode, (vmin, vmax) in limits.items()
    }
    cmaps = {
        "intensity": plt.get_cmap(intensity_cmap).copy(),
        "radial": plt.get_cmap(radial_cmap).copy(),
    }
    for cmap in cmaps.values():
        cmap.set_bad((0, 0, 0, 0))

    def measurement_at(measurement_map, path_index, point_index):
        key = (path_index, point_index)

        if hasattr(measurement_map, "get"):
            value = measurement_map.get(key, np.nan)
        else:
            try:
                value = measurement_map[key]
            except (IndexError, KeyError, TypeError):
                try:
                    value = measurement_map[path_index][point_index]
                except (IndexError, KeyError, TypeError):
                    value = np.nan

        try:
            return float(value)
        except (TypeError, ValueError):
            return np.nan

    # Build display data only when a frame is visited. A small LRU cache makes
    # nearby slider movement fast without retaining every frame in memory.
    frame_cache = OrderedDict()

    def frame_data(frame):
        if frame in frame_cache:
            frame_cache.move_to_end(frame)
            return frame_cache[frame]

        skel = skeletons[frame]
        segment_blocks = []
        segment_values = {"intensity": [], "radial": []}
        point_blocks = []
        point_values = {"intensity": [], "radial": []}

        for path_index in range(skel.n_paths):
            coordinates = np.asarray(skel.path_coordinates(path_index))
            if coordinates.ndim != 2 or coordinates.shape[1] != 2:
                raise ValueError(
                    "This viewer supports skeletons with 2D coordinates only"
                )

            # Skan returns row/column; Matplotlib expects x/y.
            xy = coordinates[:, ::-1]
            values = {}
            for mode, attribute in (
                ("intensity", "intensity_map"),
                ("radial", "radial_map"),
            ):
                measurement_map = getattr(skel, attribute)
                values[mode] = np.array([
                    measurement_at(measurement_map, path_index, point_index)
                    for point_index in range(len(coordinates))
                ])

            if len(coordinates) == 1:
                point_blocks.append(xy)
                for mode in ("intensity", "radial"):
                    point_values[mode].append(values[mode])
                continue

            if len(coordinates) < 2:
                continue

            segment_blocks.append(
                np.stack((xy[:-1], xy[1:]), axis=1)
            )

            for mode in ("intensity", "radial"):
                left = values[mode][:-1]
                right = values[mode][1:]
                left_finite = np.isfinite(left)
                right_finite = np.isfinite(right)

                averaged = np.full(len(left), np.nan)
                both = left_finite & right_finite
                averaged[both] = (left[both] + right[both]) / 2
                averaged[left_finite & ~right_finite] = left[
                    left_finite & ~right_finite
                ]
                averaged[right_finite & ~left_finite] = right[
                    right_finite & ~left_finite
                ]
                segment_values[mode].append(averaged)

        if segment_blocks:
            segments = np.concatenate(segment_blocks)
        else:
            segments = np.empty((0, 2, 2))

        if point_blocks:
            points = np.concatenate(point_blocks)
        else:
            points = np.empty((0, 2))

        data = {
            "segments": segments,
            "points": points,
            "segment_values": {
                mode: (
                    np.ma.masked_invalid(np.concatenate(segment_values[mode]))
                    if segment_values[mode]
                    else np.ma.array([])
                )
                for mode in ("intensity", "radial")
            },
            "point_values": {
                mode: (
                    np.ma.masked_invalid(np.concatenate(point_values[mode]))
                    if point_values[mode]
                    else np.ma.array([])
                )
                for mode in ("intensity", "radial")
            },
        }

        frame_cache[frame] = data
        frame_cache.move_to_end(frame)
        while len(frame_cache) > cache_size:
            frame_cache.popitem(last=False)

        return data

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.09, right=0.82, bottom=0.18, top=0.92)

    background = ax.imshow(
        np.zeros((1, 1)),
        cmap=source_cmap,
        alpha=source_alpha,
        origin="upper",
        interpolation="nearest",
        visible=False,
        zorder=0,
    )

    initial_cmap = cmaps[initial_measurement]
    initial_norm = norms[initial_measurement]
    skeleton_lines = LineCollection(
        [], cmap=initial_cmap, norm=initial_norm,
        linewidths=linewidth, capstyle="round", zorder=2,
    )
    ax.add_collection(skeleton_lines)
    isolated_points = ax.scatter(
        [], [], c=np.array([]), s=max(4, linewidth * 4),
        cmap=initial_cmap, norm=initial_norm, zorder=2,
    )

    colorbar = fig.colorbar(skeleton_lines, ax=ax, pad=0.02)
    colorbar.set_label(initial_measurement.capitalize())

    def image_shape(skel):
        shapes = []
        for attribute in ("skeleton_image", "source_image"):
            image = getattr(skel, attribute, None)
            if image is not None and np.ndim(image) >= 2:
                shapes.append(image.shape[:2])

        if shapes:
            return (
                max(shape[0] for shape in shapes),
                max(shape[1] for shape in shapes),
            )

        coordinates = np.asarray(skel.coordinates)
        return (
            int(np.max(coordinates[:, 0])) + 1,
            int(np.max(coordinates[:, 1])) + 1,
        )

    heights, widths = zip(*(image_shape(skel) for skel in skeletons))
    ax.set_xlim(-0.5, max(widths) - 0.5)
    ax.set_ylim(max(heights) - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

    slider_ax = fig.add_axes([0.14, 0.07, 0.50, 0.035])
    frame_slider = Slider(
        slider_ax, "Frame", 0, max(1, n_frames - 1),
        valinit=0, valstep=1, valfmt="%d",
    )
    if n_frames == 1:
        frame_slider.set_active(False)

    checkbox_ax = fig.add_axes([0.66, 0.025, 0.19, 0.11])
    display_options = CheckButtons(
        checkbox_ax,
        ["Radial", "Source image"],
        [initial_measurement == "radial", show_source_image],
    )

    button_ax = fig.add_axes([0.86, 0.055, 0.10, 0.055])
    play_button = Button(button_ax, "Play")
    if n_frames == 1:
        play_button.set_active(False)

    def current_mode():
        return (
            "radial"
            if display_options.get_status()[0]
            else "intensity"
        )

    source_clim_cache = {}

    def update_background(frame):
        source_requested = display_options.get_status()[1]
        source_image = getattr(skeletons[frame], "source_image", None)
        source_visible = source_requested and source_image is not None
        background.set_visible(source_visible)

        if not source_visible:
            return source_requested, source_image

        source_image = np.asarray(source_image)
        if source_image.ndim not in (2, 3):
            raise ValueError(
                f"source_image at frame {frame} must be a 2D grayscale "
                "or 3D color image"
            )

        background.set_data(source_image)
        height, width = source_image.shape[:2]
        background.set_extent(
            (-0.5, width - 0.5, height - 0.5, -0.5)
        )

        if source_image.ndim == 2:
            if source_limits is not None:
                clim = source_limits
            elif frame in source_clim_cache:
                clim = source_clim_cache[frame]
            else:
                finite = source_image[np.isfinite(source_image)]
                if finite.size == 0:
                    clim = (0, 1)
                else:
                    vmin = float(np.min(finite))
                    vmax = float(np.max(finite))
                    if vmin == vmax:
                        margin = 0.5 if vmin == 0 else abs(vmin) * 0.01
                        vmin -= margin
                        vmax += margin
                    clim = (vmin, vmax)
                source_clim_cache[frame] = clim

            background.set_clim(*clim)

        return source_requested, source_image

    def update(_=None):
        frame = int(np.clip(frame_slider.val, 0, n_frames - 1))
        mode = current_mode()
        data = frame_data(frame)
        source_requested, source_image = update_background(frame)

        skeleton_lines.set_segments(data["segments"])
        skeleton_lines.set_array(data["segment_values"][mode])
        skeleton_lines.set_cmap(cmaps[mode])
        skeleton_lines.set_norm(norms[mode])

        isolated_points.set_offsets(data["points"])
        isolated_points.set_array(data["point_values"][mode])
        isolated_points.set_cmap(cmaps[mode])
        isolated_points.set_norm(norms[mode])

        colorbar.update_normal(skeleton_lines)
        colorbar.set_label(mode.capitalize())
        title = f"Frame {frame} / {n_frames - 1} — {mode.capitalize()}"
        if source_requested and source_image is None:
            title += " — no source image"
        ax.set_title(title)
        fig.canvas.draw_idle()

    interval = max(1, round(1000 / frames_per_second))
    timer = fig.canvas.new_timer(interval=interval)
    playing = False

    def stop_playback():
        nonlocal playing
        playing = False
        timer.stop()
        play_button.label.set_text("Play")
        fig.canvas.draw_idle()

    def advance_frame():
        frame = int(frame_slider.val)

        if frame >= n_frames - 1:
            if loop:
                frame_slider.set_val(0)
            else:
                stop_playback()
            return

        next_frame = frame + 1
        frame_slider.set_val(next_frame)
        if next_frame == n_frames - 1 and not loop:
            stop_playback()

    timer.add_callback(advance_frame)

    def toggle_playback(_event):
        nonlocal playing
        if n_frames == 1:
            return

        if playing:
            stop_playback()
            return

        if int(frame_slider.val) >= n_frames - 1:
            frame_slider.set_val(0)

        playing = True
        play_button.label.set_text("Pause")
        timer.start()
        fig.canvas.draw_idle()

    def close_viewer(_event):
        timer.stop()

    frame_slider.on_changed(update)
    display_options.on_clicked(update)
    play_button.on_clicked(toggle_playback)
    fig.canvas.mpl_connect("close_event", close_viewer)

    # Keep controls and timer alive after this function returns in a notebook.
    fig._skelseq_intensity_controls = (
        frame_slider,
        display_options,
        play_button,
        timer,
        frame_cache,
    )

    update()
    if autoplay and n_frames > 1:
        toggle_playback(None)
    plt.show()

    return fig, ax, frame_slider, display_options, play_button

# End of archived implementation.
'''


# =============================================================================
# SkelSeq intensity and radial viewer
# =============================================================================

def visualize_skelseq_intensity(
    skelseq,
    initial_measurement="intensity",
    figsize=(10, 8),
    linewidth=2,
    intensity_cmap=None,
    radial_cmap="viridis",
    intensity_limits=None,
    radial_limits=None,
    radial_emphasis=False,
    radial_emphasis_yellow=10,
    radial_emphasis_red=20,
    show_source_image=False,
    source_cmap="gray",
    source_alpha=0.65,
    source_limits=None,
    frames_per_second=5,
    loop=False,
    autoplay=False,
    cache_size=8,
    track_point=None,
    track_start=0,
    track_color="white",
    track_size=None,
):
    """View a SkelSeq's intensity and radial maps frame by frame.

    Each skeleton in ``skelseq.seq`` must provide ``intensity_map`` and
    ``radial_map``. Both maps are expected to use ``(path, point_index)`` keys,
    matching the indices accepted by ``skeleton.path_coordinates(path)``.

    Measurements at adjacent points are averaged to color the line segment
    between them. Missing or non-finite measurements are drawn transparently.
    Each mode uses one color scale across the entire sequence so that colors
    are comparable between frames. If requested, each skeleton's
    ``source_image`` is shown beneath the colored skeleton. The optional
    radius-emphasis palette uses purple at 0 px, yellow at 10 px by default,
    and red at 20 px and above, making changes in thin tubes more visible.
    By default, intensity uses a four-color purple-blue-yellow-red gradient
    across its sequence-wide data range. Zooming the colorbar changes the
    displayed range for that measurement until the viewer is closed, including
    while moving between frames.

    If ``track_point`` is given, it is traced once through the sequence with
    ``skelseq.trace_point`` and marked in every frame by a hollow ring. The
    ring is drawn beneath the skeleton, so the skeleton stays fully visible
    both inside the ring and where its paths cross it. A second title line
    reports the point's current ``(path, index)`` label and its value in the
    displayed measurement, or that the point has been lost. A missing
    dictionary key, ``None``, ``-1``, or ``(-1, -1)`` counts as lost.

    Parameters
    ----------
    skelseq
        A SkelSeq whose ``seq`` contains 2D skeleton frames. Each skeleton must
        provide ``n_paths``, ``path_coordinates``, ``intensity_map``, and
        ``radial_map``; ``source_image`` is optional.
    initial_measurement : {"intensity", "radial"}
        Measurement displayed when the viewer opens.
    figsize
        Matplotlib figure size in inches.
    linewidth
        Width of the colored skeleton paths, in points.
    intensity_cmap
        Matplotlib colormap name for intensity. ``None`` selects the custom
        purple-blue-yellow-red map.
    radial_cmap
        Matplotlib colormap name for the ordinary radial display.
    intensity_limits, radial_limits
        Optional ``(minimum, maximum)`` color limits. If omitted, each range is
        calculated independently across the complete sequence.
    radial_emphasis
        Initial state of the fixed radial-emphasis palette.
    radial_emphasis_yellow, radial_emphasis_red
        Radial values mapped to yellow and red by the emphasis palette. Purple
        represents zero.
    show_source_image
        Initial state of the source-image checkbox.
    source_cmap
        Colormap used for grayscale source images.
    source_alpha
        Source-image opacity from 0 to 1.
    source_limits
        Optional ``(minimum, maximum)`` limits for grayscale source images.
        Without them, each frame is contrast-scaled independently.
    frames_per_second
        Autoplay rate.
    loop
        If true, autoplay returns to frame zero after the final frame.
    autoplay
        If true, playback starts when the viewer opens.
    cache_size
        Maximum number of prepared frame geometries retained in the LRU cache.
    track_point
        Optional ``(path_index, point_index)`` label on frame ``track_start``
        to follow through the sequence. ``None`` disables tracking.
    track_start
        Frame on which ``track_point`` is defined. It is passed to
        ``skelseq.trace_point`` as ``start``; earlier frames show no ring.
    track_color
        Color of the tracking ring. A thin black halo is always drawn beneath
        it so the ring remains legible on light and dark backgrounds.
    track_size
        Outer diameter of the tracking ring, in points. ``None`` chooses a
        size comfortably wider than ``linewidth``.

    In Jupyter, enable an interactive Matplotlib backend first, for example::

        %matplotlib widget

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure. When tracking, the traced ``(path, index)`` label
        for every frame (``None`` where absent) is stored on
        ``fig._skelseq_intensity_track``.
    ax : matplotlib.axes.Axes
        The skeleton axes.
    frame_slider : matplotlib.widgets.Slider
        Integer-valued frame selector.
    display_options : matplotlib.widgets.CheckButtons
        Checkboxes for radial mode, radial emphasis, and the source image.
    play_button : matplotlib.widgets.Button
        Play/pause control for automatic frame advancement.
    """
    skeletons = skelseq.seq
    n_frames = len(skeletons)

    if n_frames == 0:
        raise ValueError("skelseq.seq must contain at least one skeleton")
    if initial_measurement not in ("intensity", "radial"):
        raise ValueError(
            "initial_measurement must be 'intensity' or 'radial'"
        )
    if frames_per_second <= 0:
        raise ValueError("frames_per_second must be greater than zero")
    if cache_size < 1:
        raise ValueError("cache_size must be at least 1")
    if not 0 < radial_emphasis_yellow < radial_emphasis_red:
        raise ValueError(
            "radial_emphasis values must satisfy 0 < yellow < red"
        )
    if not 0 <= source_alpha <= 1:
        raise ValueError("source_alpha must be between 0 and 1")
    if source_limits is not None:
        source_vmin, source_vmax = source_limits
        if (
            not np.isfinite(source_vmin)
            or not np.isfinite(source_vmax)
            or source_vmin >= source_vmax
        ):
            raise ValueError(
                "source_limits must contain finite values with vmin < vmax"
            )

    for frame, skel in enumerate(skeletons):
        if not hasattr(skel, "intensity_map"):
            raise AttributeError(
                f"Skeleton at frame {frame} has no intensity_map"
            )
        if not hasattr(skel, "radial_map"):
            raise AttributeError(
                f"Skeleton at frame {frame} has no radial_map"
            )

    def as_track_label(value):
        # Accept tuples, lists, and NumPy pairs; reject sentinels and junk.
        if value is None:
            return None
        array = np.asarray(value)
        if array.ndim == 0 or array.size != 2:
            return None
        try:
            path_index, point_index = (int(v) for v in array.ravel())
        except (TypeError, ValueError, OverflowError):
            return None
        if path_index < 0 or point_index < 0:
            return None
        return path_index, point_index

    # Trace the optional point once, up front, so moving the slider only looks
    # up precomputed positions. Each entry is ((path, index), (row, column)),
    # or None when the point is absent from that frame.
    track_positions = None
    if track_point is not None:
        if (
            isinstance(track_start, bool)
            or not isinstance(track_start, (int, np.integer))
            or not 0 <= track_start < n_frames
        ):
            raise ValueError("track_start must be a valid integer frame index")
        if track_size is not None and (
            not np.isfinite(track_size) or track_size <= 0
        ):
            raise ValueError("track_size must be a positive finite number")

        start_label = as_track_label(track_point)
        if start_label is None:
            raise ValueError(
                "track_point must be a nonnegative (path_index, point_index) "
                "pair"
            )
        start_skeleton = skeletons[track_start]
        if start_label[0] >= start_skeleton.n_paths:
            raise ValueError(
                f"track_point {start_label} has an invalid path index for "
                f"frame {track_start}"
            )
        if start_label[1] >= len(start_skeleton.path_coordinates(start_label[0])):
            raise ValueError(
                f"track_point {start_label} has an invalid point index for "
                f"frame {track_start}"
            )

        trace_function = getattr(skelseq, "trace_point", None)
        if not callable(trace_function):
            raise AttributeError("SkelSeq has no callable trace_point method")
        try:
            if track_start == 0:
                trace = trace_function(start_label)
            else:
                trace = trace_function(start_label, start=int(track_start))
        except Exception as error:
            raise RuntimeError(
                f"trace_point failed for starting point {start_label}"
            ) from error

        track_positions = [None] * n_frames
        for frame in range(int(track_start), n_frames):
            if hasattr(trace, "get"):
                value = trace.get(frame)
            else:
                try:
                    value = trace[frame]
                except (IndexError, KeyError, TypeError):
                    value = None
            if value is None and frame == track_start:
                value = start_label

            label = as_track_label(value)
            if label is None:
                continue
            skel = skeletons[frame]
            if label[0] >= skel.n_paths:
                continue
            coordinates = np.asarray(skel.path_coordinates(label[0]))
            if label[1] >= len(coordinates):
                continue
            track_positions[frame] = (label, coordinates[label[1]])

    def map_values(measurement_map):
        if hasattr(measurement_map, "values"):
            values = measurement_map.values()
        else:
            values = np.asarray(measurement_map).ravel()

        for value in values:
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                yield value

    def sequence_limits(attribute, supplied_limits):
        if supplied_limits is not None:
            vmin, vmax = supplied_limits
            if not np.isfinite(vmin) or not np.isfinite(vmax):
                raise ValueError(f"{attribute} limits must be finite")
            if vmin >= vmax:
                raise ValueError(
                    f"{attribute} limits must satisfy vmin < vmax"
                )
            return float(vmin), float(vmax)

        vmin = np.inf
        vmax = -np.inf

        for skel in skeletons:
            for value in map_values(getattr(skel, attribute)):
                vmin = min(vmin, value)
                vmax = max(vmax, value)

        if not np.isfinite(vmin):
            raise ValueError(f"No finite values found in any {attribute}")

        # Normalize requires a nonzero range. Keep a constant-valued sequence
        # visible by adding a small, symmetric margin.
        if vmin == vmax:
            margin = 0.5 if vmin == 0 else abs(vmin) * 0.01
            vmin -= margin
            vmax += margin

        return vmin, vmax

    limits = {
        "intensity": sequence_limits("intensity_map", intensity_limits),
        "radial": sequence_limits("radial_map", radial_limits),
    }
    norms = {
        mode: Normalize(vmin=vmin, vmax=vmax)
        for mode, (vmin, vmax) in limits.items()
    }
    if intensity_cmap is None:
        intensity_display_cmap = LinearSegmentedColormap.from_list(
            "intensity_purple_blue_yellow_red",
            ["purple", "deepskyblue", "yellow", "red"],
        )
    else:
        intensity_display_cmap = plt.get_cmap(intensity_cmap).copy()

    cmaps = {
        "intensity": intensity_display_cmap,
        "radial": plt.get_cmap(radial_cmap).copy(),
    }

    radial_emphasis_cmap = LinearSegmentedColormap.from_list(
        "radial_purple_yellow_red",
        [
            (0.0, "purple"),
            (radial_emphasis_yellow / radial_emphasis_red, "yellow"),
            (1.0, "red"),
        ],
    )
    limits["radial_emphasis"] = (0, float(radial_emphasis_red))
    norms["radial_emphasis"] = Normalize(
        vmin=0,
        vmax=radial_emphasis_red,
        clip=True,
    )
    cmaps["radial_emphasis"] = radial_emphasis_cmap

    for cmap in cmaps.values():
        cmap.set_bad((0, 0, 0, 0))

    # Keep fully independent color mappings for the two measurements. This is
    # also what drives the colorbar when the display mode changes.
    scale_mappables = {
        mode: ScalarMappable(norm=norms[mode], cmap=cmaps[mode])
        for mode in ("intensity", "radial", "radial_emphasis")
    }

    def measurement_at(measurement_map, path_index, point_index):
        key = (path_index, point_index)

        if hasattr(measurement_map, "get"):
            value = measurement_map.get(key, np.nan)
        else:
            try:
                value = measurement_map[key]
            except (IndexError, KeyError, TypeError):
                try:
                    value = measurement_map[path_index][point_index]
                except (IndexError, KeyError, TypeError):
                    value = np.nan

        try:
            return float(value)
        except (TypeError, ValueError):
            return np.nan

    # Build display data only when a frame is visited. A small LRU cache makes
    # nearby slider movement fast without retaining every frame in memory.
    frame_cache = OrderedDict()

    def frame_data(frame):
        if frame in frame_cache:
            frame_cache.move_to_end(frame)
            return frame_cache[frame]

        skel = skeletons[frame]
        segment_blocks = []
        segment_values = {"intensity": [], "radial": []}
        point_blocks = []
        point_values = {"intensity": [], "radial": []}

        for path_index in range(skel.n_paths):
            coordinates = np.asarray(skel.path_coordinates(path_index))
            if coordinates.ndim != 2 or coordinates.shape[1] != 2:
                raise ValueError(
                    "This viewer supports skeletons with 2D coordinates only"
                )

            # Skan returns row/column; Matplotlib expects x/y.
            xy = coordinates[:, ::-1]
            values = {}
            for mode, attribute in (
                ("intensity", "intensity_map"),
                ("radial", "radial_map"),
            ):
                measurement_map = getattr(skel, attribute)
                values[mode] = np.array([
                    measurement_at(measurement_map, path_index, point_index)
                    for point_index in range(len(coordinates))
                ])

            if len(coordinates) == 1:
                point_blocks.append(xy)
                for mode in ("intensity", "radial"):
                    point_values[mode].append(values[mode])
                continue

            if len(coordinates) < 2:
                continue

            segment_blocks.append(
                np.stack((xy[:-1], xy[1:]), axis=1)
            )

            for mode in ("intensity", "radial"):
                left = values[mode][:-1]
                right = values[mode][1:]
                left_finite = np.isfinite(left)
                right_finite = np.isfinite(right)

                averaged = np.full(len(left), np.nan)
                both = left_finite & right_finite
                averaged[both] = (left[both] + right[both]) / 2
                averaged[left_finite & ~right_finite] = left[
                    left_finite & ~right_finite
                ]
                averaged[right_finite & ~left_finite] = right[
                    right_finite & ~left_finite
                ]
                segment_values[mode].append(averaged)

        if segment_blocks:
            segments = np.concatenate(segment_blocks)
        else:
            segments = np.empty((0, 2, 2))

        if point_blocks:
            points = np.concatenate(point_blocks)
        else:
            points = np.empty((0, 2))

        data = {
            "segments": segments,
            "points": points,
            "segment_values": {
                mode: (
                    np.ma.masked_invalid(np.concatenate(segment_values[mode]))
                    if segment_values[mode]
                    else np.ma.array([])
                )
                for mode in ("intensity", "radial")
            },
            "point_values": {
                mode: (
                    np.ma.masked_invalid(np.concatenate(point_values[mode]))
                    if point_values[mode]
                    else np.ma.array([])
                )
                for mode in ("intensity", "radial")
            },
        }

        frame_cache[frame] = data
        frame_cache.move_to_end(frame)
        while len(frame_cache) > cache_size:
            frame_cache.popitem(last=False)

        return data

    fig, ax = plt.subplots(figsize=figsize)
    # Leave room for the extra tracking line in the title.
    fig.subplots_adjust(
        left=0.09, right=0.82, bottom=0.18,
        top=0.89 if track_positions is not None else 0.92,
    )

    background = ax.imshow(
        np.zeros((1, 1)),
        cmap=source_cmap,
        alpha=source_alpha,
        origin="upper",
        interpolation="nearest",
        visible=False,
        zorder=0,
    )

    initial_scale = (
        "radial_emphasis"
        if initial_measurement == "radial" and radial_emphasis
        else initial_measurement
    )
    initial_cmap = cmaps[initial_scale]
    initial_norm = norms[initial_scale]
    skeleton_lines = LineCollection(
        [], cmap=initial_cmap, norm=initial_norm,
        linewidths=linewidth, capstyle="round", zorder=2,
    )
    ax.add_collection(skeleton_lines)
    isolated_points = ax.scatter(
        [], [], c=np.array([]), s=max(4, linewidth * 4),
        cmap=initial_cmap, norm=initial_norm, zorder=2,
    )

    # Tracking ring: hollow, and drawn beneath the skeleton (zorder < 2) but
    # above the source image (zorder 0), so it never hides any skeleton
    # pixels. A black halo under a colored ring keeps it visible on both the
    # white background and the source image.
    track_rings = []
    if track_positions is not None:
        if track_size is None:
            track_size = max(18.0, 8.0 * linewidth)
        for edge_color, edge_width, zorder in (
            ("black", 3.5, 1.0),
            (track_color, 1.75, 1.1),
        ):
            ring, = ax.plot(
                [], [],
                linestyle="none",
                marker="o",
                markersize=track_size,
                markerfacecolor="none",
                markeredgecolor=edge_color,
                markeredgewidth=edge_width,
                visible=False,
                zorder=zorder,
            )
            track_rings.append(ring)

    colorbar = fig.colorbar(
        scale_mappables[initial_scale], ax=ax, pad=0.02
    )
    if initial_scale == "radial_emphasis":
        colorbar.set_label(
            f"Radial ({radial_emphasis_yellow:g} px = yellow)"
        )
    else:
        colorbar.set_label(initial_measurement.capitalize())

    def image_shape(skel):
        shapes = []
        for attribute in ("skeleton_image", "source_image"):
            image = getattr(skel, attribute, None)
            if image is not None and np.ndim(image) >= 2:
                shapes.append(image.shape[:2])

        if shapes:
            return (
                max(shape[0] for shape in shapes),
                max(shape[1] for shape in shapes),
            )

        coordinates = np.asarray(skel.coordinates)
        return (
            int(np.max(coordinates[:, 0])) + 1,
            int(np.max(coordinates[:, 1])) + 1,
        )

    heights, widths = zip(*(image_shape(skel) for skel in skeletons))
    ax.set_xlim(-0.5, max(widths) - 0.5)
    ax.set_ylim(max(heights) - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

    slider_ax = fig.add_axes([0.14, 0.07, 0.50, 0.035])
    frame_slider = Slider(
        slider_ax, "Frame", 0, max(1, n_frames - 1),
        valinit=0, valstep=1, valfmt="%d",
    )
    if n_frames == 1:
        frame_slider.set_active(False)

    checkbox_ax = fig.add_axes([0.66, 0.012, 0.19, 0.145])
    display_options = CheckButtons(
        checkbox_ax,
        ["Radial", "Radius emphasis", "Source image"],
        [
            initial_measurement == "radial",
            radial_emphasis,
            show_source_image,
        ],
    )

    button_ax = fig.add_axes([0.86, 0.055, 0.10, 0.055])
    play_button = Button(button_ax, "Play")
    if n_frames == 1:
        play_button.set_active(False)

    def current_mode():
        return (
            "radial"
            if display_options.get_status()[0]
            else "intensity"
        )

    def current_scale():
        mode = current_mode()
        if mode == "radial" and display_options.get_status()[1]:
            return "radial_emphasis"
        return mode

    source_clim_cache = {}

    def update_background(frame):
        source_requested = display_options.get_status()[2]
        source_image = getattr(skeletons[frame], "source_image", None)
        source_visible = source_requested and source_image is not None
        background.set_visible(source_visible)

        if not source_visible:
            return source_requested, source_image

        source_image = np.asarray(source_image)
        if source_image.ndim not in (2, 3):
            raise ValueError(
                f"source_image at frame {frame} must be a 2D grayscale "
                "or 3D color image"
            )

        background.set_data(source_image)
        height, width = source_image.shape[:2]
        background.set_extent(
            (-0.5, width - 0.5, height - 0.5, -0.5)
        )

        if source_image.ndim == 2:
            if source_limits is not None:
                clim = source_limits
            elif frame in source_clim_cache:
                clim = source_clim_cache[frame]
            else:
                finite = source_image[np.isfinite(source_image)]
                if finite.size == 0:
                    clim = (0, 1)
                else:
                    vmin = float(np.min(finite))
                    vmax = float(np.max(finite))
                    if vmin == vmax:
                        margin = 0.5 if vmin == 0 else abs(vmin) * 0.01
                        vmin -= margin
                        vmax += margin
                    clim = (vmin, vmax)
                source_clim_cache[frame] = clim

            background.set_clim(*clim)

        return source_requested, source_image

    def update(_=None):
        frame = int(np.clip(frame_slider.val, 0, n_frames - 1))
        mode = current_mode()
        scale = current_scale()
        data = frame_data(frame)
        source_requested, source_image = update_background(frame)

        skeleton_lines.set_segments(data["segments"])
        skeleton_lines.set_array(data["segment_values"][mode])
        skeleton_lines.set_cmap(cmaps[scale])
        skeleton_lines.set_norm(norms[scale])

        isolated_points.set_offsets(data["points"])
        isolated_points.set_array(data["point_values"][mode])
        isolated_points.set_cmap(cmaps[scale])
        isolated_points.set_norm(norms[scale])

        colorbar.update_normal(scale_mappables[scale])
        if scale == "radial_emphasis":
            colorbar.set_label(
                f"Radial ({radial_emphasis_yellow:g} px = yellow)"
            )
        else:
            colorbar.set_label(mode.capitalize())
        title = f"Frame {frame} / {n_frames - 1} — {mode.capitalize()}"
        if scale == "radial_emphasis":
            title += " (radius emphasis)"
        if source_requested and source_image is None:
            title += " — no source image"
        title += tracking_text(frame, mode)
        ax.set_title(title)
        fig.canvas.draw_idle()

    def tracking_text(frame, mode):
        # Move the ring and describe the tracked point for this frame.
        if track_positions is None:
            return ""

        start_text = f"({start_label[0]}, {start_label[1]})"
        position = track_positions[frame]
        for ring in track_rings:
            ring.set_visible(position is not None)

        if position is not None:
            (path_index, point_index), (row, column) = position
            for ring in track_rings:
                ring.set_data([column], [row])
            value = measurement_at(
                getattr(skeletons[frame], f"{mode}_map"),
                path_index,
                point_index,
            )
            value_text = f"{value:.4g}" if np.isfinite(value) else "n/a"
            return (
                f"\nTracked {start_text} → ({path_index}, {point_index}): "
                f"{mode} = {value_text}"
            )

        if frame < track_start:
            return f"\nTracked {start_text}: tracking begins at frame {track_start}"

        lost_since = frame
        while (
            lost_since > track_start
            and track_positions[lost_since - 1] is None
        ):
            lost_since -= 1
        return f"\nTracked {start_text}: lost since frame {lost_since}"

    interval = max(1, round(1000 / frames_per_second))
    timer = fig.canvas.new_timer(interval=interval)
    playing = False

    def stop_playback():
        nonlocal playing
        playing = False
        timer.stop()
        play_button.label.set_text("Play")
        fig.canvas.draw_idle()

    def advance_frame():
        frame = int(frame_slider.val)

        if frame >= n_frames - 1:
            if loop:
                frame_slider.set_val(0)
            else:
                stop_playback()
            return

        next_frame = frame + 1
        frame_slider.set_val(next_frame)
        if next_frame == n_frames - 1 and not loop:
            stop_playback()

    timer.add_callback(advance_frame)

    def toggle_playback(_event):
        nonlocal playing
        if n_frames == 1:
            return

        if playing:
            stop_playback()
            return

        if int(frame_slider.val) >= n_frames - 1:
            frame_slider.set_val(0)

        playing = True
        play_button.label.set_text("Pause")
        timer.start()
        fig.canvas.draw_idle()

    def close_viewer(_event):
        timer.stop()

    frame_slider.on_changed(update)
    display_options.on_clicked(update)
    play_button.on_clicked(toggle_playback)
    fig.canvas.mpl_connect("close_event", close_viewer)

    # Keep controls and timer alive after this function returns in a notebook.
    fig._skelseq_intensity_controls = (
        frame_slider,
        display_options,
        play_button,
        timer,
        frame_cache,
    )
    if track_positions is not None:
        fig._skelseq_intensity_track = [
            None if position is None else position[0]
            for position in track_positions
        ]

    update()
    if autoplay and n_frames > 1:
        toggle_playback(None)
    plt.show()

    return fig, ax, frame_slider, display_options, play_button


# =============================================================================
# Kymograph construction and plotting
# =============================================================================

def _ordered_path_points(skel, path_indices):
    """Arrange connected paths and their points into one open line.

    Parameters
    ----------
    skel
        The first 2D Skeleton in a sequence.
    path_indices
        Unique path indices on ``skel``.

    Returns
    -------
    tuple or None
        ``None`` when the paths do not join into one unbranched open line
        (they branch, have gaps, or close into a loop). Otherwise a tuple of:

        ordered_points : list of tuple
            ``(path_index, point_index)`` labels in traversal order. A shared
            path endpoint appears only once.
        ordered_paths : list of int
            Path indices in traversal order.
        orientations : list of bool
            ``True`` when the stored path order is used and ``False`` when
            reversed.
        row_path_ids : list of int
            Initial path associated with each entry of ``ordered_points``.

    Invalid input (no paths, duplicates, out-of-range or empty paths, non-2D
    coordinates) still raises an error.
    """
    path_indices = [int(path_index) for path_index in path_indices]

    if not path_indices:
        raise ValueError("path_indices must contain at least one path")
    if len(set(path_indices)) != len(path_indices):
        raise ValueError("path_indices must not contain duplicates")

    path_coordinates = {}
    endpoints = {}
    endpoint_to_paths = {}
    has_closed_path = False

    for path_index in path_indices:
        if path_index < 0 or path_index >= skel.n_paths:
            raise IndexError(f"Path {path_index} is outside the first skeleton")

        coordinates = np.asarray(skel.path_coordinates(path_index))
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError("This function supports 2D skeletons only")
        if len(coordinates) == 0:
            raise ValueError(f"Path {path_index} contains no points")

        start = tuple(coordinates[0])
        end = tuple(coordinates[-1])
        if start == end and len(path_indices) > 1:
            # A closed path cannot be part of a multi-path line.
            has_closed_path = True

        path_coordinates[path_index] = coordinates
        endpoints[path_index] = (start, end)
        endpoint_to_paths.setdefault(start, []).append(path_index)
        endpoint_to_paths.setdefault(end, []).append(path_index)

    if len(path_indices) == 1:
        path_index = path_indices[0]
        labels = [
            (path_index, point_index)
            for point_index in range(len(path_coordinates[path_index]))
        ]
        return labels, [path_index], [True], [path_index] * len(labels)

    if has_closed_path:
        return None

    # Branching: three or more selected paths meet at one endpoint.
    if any(len(paths) > 2 for paths in endpoint_to_paths.values()):
        return None

    # Gaps or loops: an open line has exactly two free endpoints.
    free_endpoints = [
        endpoint
        for endpoint, paths in endpoint_to_paths.items()
        if len(paths) == 1
    ]
    if len(free_endpoints) != 2:
        return None

    # Start with whichever end path appeared first in the supplied list. This
    # makes the direction deterministic while still allowing either global
    # direction to be considered the natural order.
    terminal_paths = {
        endpoint_to_paths[endpoint][0] for endpoint in free_endpoints
    }
    start_path = next(
        path_index
        for path_index in path_indices
        if path_index in terminal_paths
    )
    current_endpoint = next(
        endpoint
        for endpoint in endpoints[start_path]
        if len(endpoint_to_paths[endpoint]) == 1
    )

    ordered_paths = []
    orientations = []
    visited = set()

    while len(visited) < len(path_indices):
        candidates = [
            path_index
            for path_index in endpoint_to_paths[current_endpoint]
            if path_index not in visited
        ]
        if len(candidates) != 1:
            # e.g. a line plus a separate loop made of several paths
            return None

        path_index = candidates[0]
        start, end = endpoints[path_index]

        if start == current_endpoint:
            forward = True
            current_endpoint = end
        elif end == current_endpoint:
            forward = False
            current_endpoint = start
        else:
            return None

        ordered_paths.append(path_index)
        orientations.append(forward)
        visited.add(path_index)

    ordered_points = []
    row_path_ids = []

    for position, (path_index, forward) in enumerate(
        zip(ordered_paths, orientations)
    ):
        labels = [
            (path_index, point_index)
            for point_index in range(len(path_coordinates[path_index]))
        ]
        if not forward:
            labels.reverse()

        # Adjacent Skan paths both contain their shared endpoint. Keep it only
        # once in the union, assigning it to the preceding path.
        if position > 0:
            labels = labels[1:]

        ordered_points.extend(labels)
        row_path_ids.extend([path_index] * len(labels))

    return ordered_points, ordered_paths, orientations, row_path_ids


def _path_by_path_points(skel, path_indices):
    """Lay out paths one after another, each from its first point to its last.

    Used for the whole skeleton and for selections that do not form one open
    line. Paths keep the order given; for the whole skeleton that is path 0,
    1, 2, ..., the same order as the tube-element heatmaps. Every point of
    every path gets a row, so a junction shared by several paths appears once
    per path.

    Returns the same four lists as ``_ordered_path_points``.
    """
    path_indices = [int(path_index) for path_index in path_indices]
    ordered_points = []
    row_path_ids = []

    for path_index in path_indices:
        coordinates = np.asarray(skel.path_coordinates(path_index))
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError("This function supports 2D skeletons only")
        ordered_points.extend(
            (path_index, point_index) for point_index in range(len(coordinates))
        )
        row_path_ids.extend([path_index] * len(coordinates))

    return ordered_points, path_indices, [True] * len(path_indices), row_path_ids


def _normalize_point(point):
    """Convert one correspondence value to a valid point label.

    Parameters
    ----------
    point
        Candidate scalar or two-value ``(path_index, point_index)`` object.

    Returns
    -------
    tuple or None
        A nonnegative integer point label, or ``None`` for a missing sentinel
        or malformed value.
    """
    if point is None:
        return None

    array = np.asarray(point)
    if array.ndim == 0:
        try:
            value = float(array)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(value) or value < 0:
            return None
        return None

    if array.size != 2:
        return None

    try:
        path_index, point_index = array.ravel()
        path_index = int(path_index)
        point_index = int(point_index)
    except (TypeError, ValueError, OverflowError):
        return None

    if path_index < 0 or point_index < 0:
        return None
    return path_index, point_index


def _measurement_value(measurement_map, point):
    """Read a numeric measurement for one ``(path, point)`` label.

    Parameters
    ----------
    measurement_map
        Dictionary-like map or nested/indexable measurement array.
    point
        ``(path_index, point_index)`` lookup key.

    Returns
    -------
    float
        The finite measurement, or ``numpy.nan`` when missing or nonnumeric.
    """
    if hasattr(measurement_map, "get"):
        value = measurement_map.get(point, np.nan)
    else:
        try:
            value = measurement_map[point]
        except (IndexError, KeyError, TypeError):
            try:
                value = measurement_map[point[0]][point[1]]
            except (IndexError, KeyError, TypeError):
                value = np.nan

    try:
        value = float(value)
    except (TypeError, ValueError):
        return np.nan

    return value if np.isfinite(value) else np.nan


def make_skelseq_kymograph(skelseq, path_indices=None, measurement="intensity"):
    """Build a point-by-time kymograph for a set of paths or the whole skeleton.

    Parameters
    ----------
    skelseq
        A SkelSeq whose ``seq`` attribute contains the skeleton frames.
    path_indices
        Path indices on the first skeleton, or ``None`` (default) for every
        path. Rows are laid out in one of two ways, recorded as
        ``info["layout"]``:

        ``"line"``: the selected paths join end-to-end into one unbranched,
            open line. Rows follow the line, reversing paths where needed,
            and each shared endpoint appears once.
        ``"paths"``: anything else (branches, gaps, loops), and always when
            ``path_indices`` is ``None``. Paths are placed one after another
            in the order given (path 0, 1, 2, ... for the whole skeleton),
            each from its first point to its last. This matches the row order
            of the tube-element heatmaps. Junction points shared by several
            paths appear once per path.
    measurement : {"intensity", "radial"}
        Which stored measurement to place in the kymograph.

    Returns
    -------
    kymograph : ndarray
        A ``(surviving_points, frames)`` array. Rows follow the layout above
        and columns follow time.
    info : dict
        Layout, ordering, orientation, path-span, and removed-point
        information used by ``plot_skelseq_kymograph``.

    Notes
    -----
    A starting point is removed completely if its correspondence becomes
    missing or invalid in any later frame. Missing measurement values alone do
    not remove a point; they appear as NaN in the returned array.
    """
    if measurement not in ("intensity", "radial"):
        raise ValueError("measurement must be 'intensity' or 'radial'")

    skeletons = skelseq.seq
    if not skeletons:
        raise ValueError("skelseq.seq must contain at least one skeleton")

    measurement_attribute = f"{measurement}_map"
    for frame, skel in enumerate(skeletons):
        if not hasattr(skel, measurement_attribute):
            raise AttributeError(
                f"Skeleton at frame {frame} has no {measurement_attribute}"
            )

    if path_indices is None:
        layout = "paths"
        arrangement = _path_by_path_points(
            skeletons[0], range(skeletons[0].n_paths)
        )
    else:
        layout = "line"
        arrangement = _ordered_path_points(skeletons[0], path_indices)
        if arrangement is None:
            layout = "paths"
            arrangement = _path_by_path_points(skeletons[0], path_indices)
    ordered_points, ordered_paths, orientations, row_path_ids = arrangement

    if len(skeletons) > 1:
        needs_correspondence = any(
            getattr(skel, "point_correspondence", None) is None
            for skel in skeletons[:-1]
        )
        if needs_correspondence:
            generator = getattr(
                skelseq,
                "generate_skeleton_point_correspondences",
                None,
            )
            if generator is None:
                raise AttributeError(
                    "SkelSeq has no method for generating point correspondences"
                )
            generator(force=False)

    path_length_cache = {}

    def point_exists(frame, point):
        path_index, point_index = point
        skel = skeletons[frame]
        if path_index < 0 or path_index >= skel.n_paths:
            return False

        cache_key = (frame, path_index)
        if cache_key not in path_length_cache:
            path_length_cache[cache_key] = len(
                skel.path_coordinates(path_index)
            )
        return point_index < path_length_cache[cache_key]

    missing = object()

    def next_point(frame, point):
        correspondence = skeletons[frame].point_correspondence
        if hasattr(correspondence, "get"):
            value = correspondence.get(point, missing)
        else:
            try:
                value = correspondence[point]
            except (IndexError, KeyError, TypeError):
                value = missing

        if value is missing:
            return None, "no dictionary entry"

        value = _normalize_point(value)
        if value is None:
            return None, "missing correspondence"
        if not point_exists(frame + 1, value):
            return None, "invalid target point"
        return value, None

    kept_rows = []
    kept_points = []
    kept_row_path_ids = []
    removed_points = []

    for starting_point, starting_path in zip(ordered_points, row_path_ids):
        trace = [starting_point]
        current_point = starting_point
        removal = None

        for frame in range(len(skeletons) - 1):
            current_point, reason = next_point(frame, current_point)
            if current_point is None:
                removal = {
                    "point": starting_point,
                    "first_missing_frame": frame + 1,
                    "reason": reason,
                }
                break
            trace.append(current_point)

        if removal is not None:
            removed_points.append(removal)
            continue

        values = [
            _measurement_value(
                getattr(skeletons[frame], measurement_attribute),
                trace[frame],
            )
            for frame in range(len(skeletons))
        ]
        kept_rows.append(values)
        kept_points.append(starting_point)
        kept_row_path_ids.append(starting_path)

    if kept_rows:
        kymograph = np.asarray(kept_rows, dtype=float)
    else:
        kymograph = np.empty((0, len(skeletons)), dtype=float)

    path_spans = []
    row_start = 0
    for path_index in ordered_paths:
        count = kept_row_path_ids.count(path_index)
        if count:
            path_spans.append({
                "path": path_index,
                "start_row": row_start,
                "stop_row": row_start + count,
            })
            row_start += count

    info = {
        "measurement": measurement,
        "layout": layout,
        "ordered_paths": ordered_paths,
        "orientations": orientations,
        "starting_points": kept_points,
        "row_path_ids": kept_row_path_ids,
        "path_spans": path_spans,
        "n_initial_points": len(ordered_points),
        "n_surviving_points": len(kept_points),
        "n_removed_points": len(removed_points),
        "removed_points": removed_points,
        "n_frames": len(skeletons),
    }

    print(
        f"Removed {len(removed_points)} of {len(ordered_points)} points "
        "because they did not persist through the full sequence."
    )

    return kymograph, info


def plot_skelseq_kymograph(
    kymograph,
    info,
    figsize=(10, 6),
    cmap=None,
    limits=None,
    interpolation="nearest",
):
    """Plot a kymograph and label rows by their initial skeleton paths.

    Parameters
    ----------
    kymograph
        Two-dimensional array with point positions in rows and frames in
        columns, as returned by ``make_skelseq_kymograph``.
    info
        Metadata dictionary returned with ``kymograph``.
    figsize
        Matplotlib figure size in inches.
    cmap
        Optional Matplotlib colormap name or object. The default depends on the
        measurement recorded in ``info``.
    limits
        Optional ``(minimum, maximum)`` color limits.
    interpolation
        Interpolation mode passed directly to ``imshow``.

    Returns
    -------
    figure : matplotlib.figure.Figure
        The created figure.
    axis : matplotlib.axes.Axes
        The kymograph axes.
    image : matplotlib.image.AxesImage
        Image artist containing the kymograph array.
    colorbar : matplotlib.colorbar.Colorbar
        Measurement colorbar.
    """
    kymograph = np.asarray(kymograph)
    if kymograph.ndim != 2:
        raise ValueError("kymograph must be a 2D array")
    if kymograph.shape[0] == 0:
        raise ValueError("The kymograph has no surviving points to plot")
    if info.get("n_frames") != kymograph.shape[1]:
        raise ValueError("info does not match the kymograph's time dimension")

    measurement = info.get("measurement", "measurement")
    if cmap is None:
        cmap = "magma" if measurement == "intensity" else "viridis"

    vmin = vmax = None
    if limits is not None:
        vmin, vmax = limits
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin >= vmax:
            raise ValueError("limits must contain finite values with vmin < vmax")

    figure, axis = plt.subplots(figsize=figsize)
    image = axis.imshow(
        kymograph,
        origin="upper",
        aspect="auto",
        interpolation=interpolation,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )

    path_spans = info.get("path_spans", [])
    path_centers = [
        (span["start_row"] + span["stop_row"] - 1) / 2
        for span in path_spans
    ]
    # Whole-skeleton kymographs can have hundreds of paths; only label paths
    # when the labels can be read.
    if len(path_spans) <= 30:
        axis.set_yticks(path_centers)
        axis.set_yticklabels([
            f"Path {span['path']}" for span in path_spans
        ])

    for span in path_spans[:-1]:
        axis.axhline(
            span["stop_row"] - 0.5,
            color="white",
            linewidth=1,
            alpha=0.8,
        )

    axis.set_xlabel("Frame")
    if info.get("layout", "line") == "line":
        axis.set_ylabel("Position along the selected line")
    else:
        axis.set_ylabel("Point (path by path, start to end)")
    axis.set_title(f"{measurement.capitalize()} kymograph")

    colorbar = figure.colorbar(image, ax=axis, pad=0.02)
    colorbar.set_label(measurement.capitalize())
    figure.tight_layout()
    plt.show()

    return figure, axis, image, colorbar
# =============================================================================
# Tube-element sequence viewer
# =============================================================================

def _find_split_function(split_function):
    """Resolve the tube-splitting callback used by the element viewer.

    Parameters
    ----------
    split_function
        Explicit callable or ``None``. When omitted, the function searches this
        module and then the notebook's ``__main__`` namespace for
        ``generate_all_splits``.

    Returns
    -------
    callable
        A function accepting ``(skeleton, tube_length)`` and returning split
        points, lengths, and midpoints.
    """
    if split_function is not None:
        if not callable(split_function):
            raise TypeError("split_function must be callable")
        return split_function

    candidate = globals().get("generate_all_splits")
    if not callable(candidate):
        candidate = getattr(__main__, "generate_all_splits", None)

    if not callable(candidate):
        raise NameError(
            "generate_all_splits was not found. Define it before calling "
            "this function, or pass split_function=generate_all_splits."
        )
    return candidate


def _tagged_points_by_path(tagged_points, name, n_paths):
    """Group tagged point indices by path.

    Parameters
    ----------
    tagged_points
        Iterable of ``(path_index, point_index)`` pairs.
    name
        Human-readable value name used in validation errors.
    n_paths
        Number of valid paths in the skeleton.

    Returns
    -------
    dict
        Dictionary mapping every path index in ``range(n_paths)`` to its list
        of point indices.
    """
    by_path = {path_index: [] for path_index in range(n_paths)}

    for point in tagged_points:
        try:
            path_index, point_index = point
            path_index = int(path_index)
            point_index = int(point_index)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                f"Every {name} entry must have the form (path, index)"
            ) from None

        if path_index < 0 or path_index >= n_paths:
            raise ValueError(
                f"{name} contains invalid path index {path_index}"
            )
        by_path[path_index].append(point_index)

    return by_path


def _make_tube_elements(first_skeleton, tube_length, split_function):
    """Convert split points and midpoints into explicit tube definitions.

    Parameters
    ----------
    first_skeleton
        Skeleton on which the tube elements are initially defined.
    tube_length
        Target element length passed to ``split_function``.
    split_function
        Callable returning ``(split_points, tube_lengths, midpoints)``.

    Returns
    -------
    tube_elements : list of dict
        Element records containing their path, local element number, start,
        end, midpoint, and constituent ``(path, point)`` labels.
    tube_lengths
        Length information returned unchanged by ``split_function``.
    """
    result = split_function(first_skeleton, tube_length)
    if not isinstance(result, (tuple, list)) or len(result) != 3:
        raise ValueError(
            "generate_all_splits must return "
            "(split_points, lengths, midpoints)"
        )

    split_points, tube_lengths, midpoints = result
    splits_by_path = _tagged_points_by_path(
        split_points, "split point", first_skeleton.n_paths
    )
    midpoints_by_path = _tagged_points_by_path(
        midpoints, "midpoint", first_skeleton.n_paths
    )

    tube_elements = []

    for path_index in range(first_skeleton.n_paths):
        path_size = len(first_skeleton.path_coordinates(path_index))
        splits = splits_by_path[path_index]
        mids = midpoints_by_path[path_index]

        if len(splits) != len(mids):
            raise ValueError(
                f"Path {path_index} has {len(splits)} split points but "
                f"{len(mids)} midpoints"
            )
        if not splits:
            raise ValueError(
                f"generate_all_splits returned no tube elements for path "
                f"{path_index}"
            )
        if any(
            split < 0 or split >= path_size
            for split in splits
        ):
            raise ValueError(f"Path {path_index} has an invalid split index")
        if any(
            later <= earlier
            for earlier, later in zip(splits[:-1], splits[1:])
        ):
            raise ValueError(
                f"Split indices for path {path_index} must increase"
            )
        if splits[-1] != path_size - 1:
            raise ValueError(
                f"The final split for path {path_index} must be its last point"
            )

        element_start = 0
        for path_element_index, (element_end, midpoint) in enumerate(
            zip(splits, mids)
        ):
            if midpoint < element_start or midpoint > element_end:
                raise ValueError(
                    f"Midpoint {midpoint} is outside tube element "
                    f"{path_element_index} on path {path_index}"
                )

            tube_elements.append({
                "element": len(tube_elements),
                "path": path_index,
                "path_element": path_element_index,
                "start": element_start,
                "end": element_end,
                "start_point": (path_index, element_start),
                "end_point": (path_index, element_end),
                "midpoint": (path_index, midpoint),
                "points": [
                    (path_index, point_index)
                    for point_index in range(element_start, element_end + 1)
                ],
            })
            element_start = element_end

    return tube_elements, tube_lengths


def _normalize_point(point):
    """Convert one tube-element correspondence value to a point label.

    Parameters
    ----------
    point
        Candidate two-value ``(path_index, point_index)`` object.

    Returns
    -------
    tuple or None
        A nonnegative integer point label, or ``None`` for missing or malformed
        correspondence data.
    """
    if point is None:
        return None

    array = np.asarray(point)
    if array.ndim == 0 or array.size != 2:
        return None

    try:
        path_index, point_index = array.ravel()
        path_index = int(path_index)
        point_index = int(point_index)
    except (TypeError, ValueError, OverflowError):
        return None

    if path_index < 0 or point_index < 0:
        return None
    return path_index, point_index


def _measurement_value(measurement_map, point):
    """Read a tube-element midpoint measurement.

    Parameters
    ----------
    measurement_map
        Dictionary-like map or nested/indexable measurement array.
    point
        ``(path_index, point_index)`` key, or ``None``.

    Returns
    -------
    float
        The finite measurement, or ``numpy.nan`` when unavailable.
    """
    if point is None:
        return np.nan

    if hasattr(measurement_map, "get"):
        value = measurement_map.get(point, np.nan)
    else:
        try:
            value = measurement_map[point]
        except (IndexError, KeyError, TypeError):
            try:
                value = measurement_map[point[0]][point[1]]
            except (IndexError, KeyError, TypeError):
                value = np.nan

    try:
        value = float(value)
    except (TypeError, ValueError):
        return np.nan

    return value if np.isfinite(value) else np.nan


def _normalize_element_values(values):
    """Normalize every tube element independently across time.

    Parameters
    ----------
    values
        Two-dimensional array shaped ``(tube_elements, frames)``. Non-finite
        entries are excluded from each element's statistics.

    Returns
    -------
    normalized : numpy.ndarray
        Z-scores with the same shape as ``values``. Finite entries in a
        zero-variance row become zero.
    means : numpy.ndarray
        Per-element means, shaped ``(tube_elements,)``.
    standard_deviations : numpy.ndarray
        Per-element population standard deviations, shaped
        ``(tube_elements,)``.
    """
    normalized = np.full(values.shape, np.nan, dtype=float)
    means = np.full(values.shape[0], np.nan, dtype=float)
    standard_deviations = np.full(values.shape[0], np.nan, dtype=float)

    for element_index, row in enumerate(values):
        finite = np.isfinite(row)
        if not np.any(finite):
            continue

        mean = float(np.mean(row[finite]))
        standard_deviation = float(np.std(row[finite]))
        means[element_index] = mean
        standard_deviations[element_index] = standard_deviation

        if standard_deviation == 0:
            normalized[element_index, finite] = 0
        else:
            normalized[element_index, finite] = (
                row[finite] - mean
            ) / standard_deviation

    return normalized, means, standard_deviations


def visualize_skelseq_tube_elements(
    skelseq,
    tube_length,
    normalize=False,
    initial_measurement="intensity",
    split_function=None,
    figsize=(10, 8),
    linewidth=3,
    intensity_cmap=None,
    radial_cmap="viridis",
    normalized_cmap="coolwarm",
    intensity_limits=None,
    radial_limits=None,
    show_source_image=False,
    source_cmap="gray",
    source_alpha=0.65,
    source_limits=None,
    frames_per_second=5,
    loop=False,
    autoplay=False,
    cache_size=8,
):
    """View midpoint measurements across traced tube elements.

    ``generate_all_splits`` is applied only to the first skeleton. Every point
    and midpoint in each resulting tube element is then followed through the
    sequence using the skeletons' ``point_correspondence`` dictionaries. In a
    given frame, all visible segments of an element receive the measurement at
    that element's traced midpoint.

    When ``normalize=True``, intensity and radial measurements are normalized
    separately. For each measurement, every tube element receives its own mean
    and population standard deviation across time. A constant-valued element
    is displayed as zero rather than producing a division-by-zero value.

    If this function is imported into the notebook where ``generate_all_splits``
    is defined, it will find that function automatically. Otherwise, pass it as
    ``split_function=generate_all_splits``.

    Parameters
    ----------
    skelseq
        A SkelSeq whose ``seq`` contains 2D skeleton frames with
        ``point_correspondence``, ``intensity_map``, and ``radial_map`` data.
    tube_length
        Positive target length passed to ``generate_all_splits``.
    normalize
        If true, convert every element's intensity and radial time series to
        separate z-scores.
    initial_measurement : {"intensity", "radial"}
        Measurement displayed when the viewer opens.
    split_function
        Optional tube-splitting callable. If ``None``, the viewer searches for
        ``generate_all_splits`` in this module and the notebook namespace.
    figsize
        Matplotlib figure size in inches.
    linewidth
        Width of tube-element paths, in points.
    intensity_cmap, radial_cmap
        Colormaps used for unnormalized intensity and radial measurements.
        ``intensity_cmap=None`` selects the custom four-color map.
    normalized_cmap
        Diverging colormap used for both normalized modes. Intensity and radial
        still retain independent normalization statistics and color limits.
    intensity_limits, radial_limits
        Optional ``(minimum, maximum)`` display limits. They apply to raw data
        or z-scores according to ``normalize``.
    show_source_image
        Initial state of the source-image checkbox.
    source_cmap
        Colormap used for grayscale source images.
    source_alpha
        Source-image opacity from 0 to 1.
    source_limits
        Optional ``(minimum, maximum)`` limits for grayscale source images.
    frames_per_second
        Autoplay rate.
    loop
        If true, autoplay returns to frame zero after the final frame.
    autoplay
        If true, playback starts when the viewer opens.
    cache_size
        Maximum number of prepared frame geometries retained in the LRU cache.

    In Jupyter, enable an interactive Matplotlib backend first, for example::

        %matplotlib widget

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure. Detailed tube definitions, traces, measurements,
        statistics, and limits are stored on ``fig._skelseq_tube_element_data``.
    ax : matplotlib.axes.Axes
        The skeleton axes.
    frame_slider : matplotlib.widgets.Slider
        Integer-valued frame selector.
    display_options : matplotlib.widgets.CheckButtons
        Checkboxes for radial mode and the source image.
    play_button : matplotlib.widgets.Button
        Play/pause control for automatic frame advancement.
    """
    skeletons = skelseq.seq
    n_frames = len(skeletons)

    if n_frames == 0:
        raise ValueError("skelseq.seq must contain at least one skeleton")
    if not np.isfinite(tube_length) or tube_length <= 0:
        raise ValueError("tube_length must be a finite positive number")
    if initial_measurement not in ("intensity", "radial"):
        raise ValueError(
            "initial_measurement must be 'intensity' or 'radial'"
        )
    if frames_per_second <= 0:
        raise ValueError("frames_per_second must be greater than zero")
    if cache_size < 1:
        raise ValueError("cache_size must be at least 1")
    if not 0 <= source_alpha <= 1:
        raise ValueError("source_alpha must be between 0 and 1")
    if source_limits is not None:
        source_vmin, source_vmax = source_limits
        if (
            not np.isfinite(source_vmin)
            or not np.isfinite(source_vmax)
            or source_vmin >= source_vmax
        ):
            raise ValueError(
                "source_limits must contain finite values with vmin < vmax"
            )

    for frame, skel in enumerate(skeletons):
        for attribute in ("intensity_map", "radial_map"):
            if not hasattr(skel, attribute):
                raise AttributeError(
                    f"Skeleton at frame {frame} has no {attribute}"
                )

    split_function = _find_split_function(split_function)
    tube_elements, tube_lengths = _make_tube_elements(
        skeletons[0], tube_length, split_function
    )

    if n_frames > 1:
        needs_correspondence = any(
            getattr(skel, "point_correspondence", None) is None
            for skel in skeletons[:-1]
        )
        if needs_correspondence:
            generator = getattr(
                skelseq,
                "generate_skeleton_point_correspondences",
                None,
            )
            if generator is None:
                raise AttributeError(
                    "SkelSeq has no method for generating point correspondences"
                )
            generator(force=False)

    path_length_cache = {}

    def point_exists(frame, point):
        path_index, point_index = point
        skel = skeletons[frame]
        if path_index < 0 or path_index >= skel.n_paths:
            return False

        cache_key = (frame, path_index)
        if cache_key not in path_length_cache:
            path_length_cache[cache_key] = len(
                skel.path_coordinates(path_index)
            )
        return point_index < path_length_cache[cache_key]

    missing = object()

    def correspondence_value(frame, point):
        correspondence = skeletons[frame].point_correspondence
        if hasattr(correspondence, "get"):
            value = correspondence.get(point, missing)
        else:
            try:
                value = correspondence[point]
            except (IndexError, KeyError, TypeError):
                value = missing

        if value is missing:
            return None

        value = _normalize_point(value)
        if value is None or not point_exists(frame + 1, value):
            return None
        return value

    trace_cache = {}

    def trace_point(starting_point):
        if starting_point in trace_cache:
            return trace_cache[starting_point]

        trace = [starting_point]
        current_point = starting_point

        for frame in range(n_frames - 1):
            if current_point is None:
                trace.append(None)
                continue

            current_point = correspondence_value(frame, current_point)
            trace.append(current_point)

        trace_cache[starting_point] = trace
        return trace

    for element in tube_elements:
        for point in element["points"]:
            trace_point(point)
        element["start_trace"] = trace_point(element["start_point"])
        element["end_trace"] = trace_point(element["end_point"])
        element["midpoint_trace"] = trace_point(element["midpoint"])

    raw_values = {
        "intensity": np.full((len(tube_elements), n_frames), np.nan),
        "radial": np.full((len(tube_elements), n_frames), np.nan),
    }

    for element_index, element in enumerate(tube_elements):
        for frame, midpoint in enumerate(element["midpoint_trace"]):
            for mode, attribute in (
                ("intensity", "intensity_map"),
                ("radial", "radial_map"),
            ):
                raw_values[mode][element_index, frame] = _measurement_value(
                    getattr(skeletons[frame], attribute), midpoint
                )

    statistics = {}
    if normalize:
        display_values = {}
        for mode in ("intensity", "radial"):
            values, means, standard_deviations = _normalize_element_values(
                raw_values[mode]
            )
            display_values[mode] = values
            statistics[mode] = {
                "mean": means,
                "standard_deviation": standard_deviations,
            }
    else:
        display_values = raw_values

    def display_limits(mode, supplied_limits):
        if supplied_limits is not None:
            vmin, vmax = supplied_limits
            if not np.isfinite(vmin) or not np.isfinite(vmax):
                raise ValueError(f"{mode}_limits must be finite")
            if vmin >= vmax:
                raise ValueError(
                    f"{mode}_limits must satisfy vmin < vmax"
                )
            return float(vmin), float(vmax)

        finite = display_values[mode][np.isfinite(display_values[mode])]
        if finite.size == 0:
            raise ValueError(
                f"No finite tube-element {mode} measurements were found"
            )

        vmin = float(np.min(finite))
        vmax = float(np.max(finite))

        if normalize:
            largest = max(abs(vmin), abs(vmax))
            if largest == 0:
                largest = 1
            return -largest, largest

        if vmin == vmax:
            margin = 0.5 if vmin == 0 else abs(vmin) * 0.01
            vmin -= margin
            vmax += margin
        return vmin, vmax

    limits = {
        "intensity": display_limits("intensity", intensity_limits),
        "radial": display_limits("radial", radial_limits),
    }
    norms = {
        mode: Normalize(vmin=vmin, vmax=vmax)
        for mode, (vmin, vmax) in limits.items()
    }

    if normalize:
        cmaps = {
            "intensity": plt.get_cmap(normalized_cmap).copy(),
            "radial": plt.get_cmap(normalized_cmap).copy(),
        }
    else:
        if intensity_cmap is None:
            intensity_display_cmap = LinearSegmentedColormap.from_list(
                "tube_intensity_purple_blue_yellow_red",
                ["purple", "deepskyblue", "yellow", "red"],
            )
        else:
            intensity_display_cmap = plt.get_cmap(intensity_cmap).copy()

        cmaps = {
            "intensity": intensity_display_cmap,
            "radial": plt.get_cmap(radial_cmap).copy(),
        }

    for cmap in cmaps.values():
        cmap.set_bad((0, 0, 0, 0))

    scale_mappables = {
        mode: ScalarMappable(norm=norms[mode], cmap=cmaps[mode])
        for mode in ("intensity", "radial")
    }

    frame_cache = OrderedDict()

    def frame_data(frame):
        if frame in frame_cache:
            frame_cache.move_to_end(frame)
            return frame_cache[frame]

        segment_blocks = []
        segment_elements = []
        point_blocks = []
        point_elements = []
        current_paths = {}

        def point_coordinate(point):
            if point is None:
                return None

            path_index, point_index = point
            if path_index not in current_paths:
                current_paths[path_index] = np.asarray(
                    skeletons[frame].path_coordinates(path_index)
                )
            return current_paths[path_index][point_index][::-1]

        for element_index, element in enumerate(tube_elements):
            start = element["start_trace"][frame]
            end = element["end_trace"][frame]
            midpoint = element["midpoint_trace"][frame]

            # Usually all three defining points remain on one current path. In
            # that case, use every current point between the traced boundaries,
            # including points introduced after the first frame.
            if (
                start is not None
                and end is not None
                and midpoint is not None
                and start[0] == end[0] == midpoint[0]
                and min(start[1], end[1]) <= midpoint[1]
                and midpoint[1] <= max(start[1], end[1])
            ):
                step = 1 if start[1] <= end[1] else -1
                current_points = [
                    (start[0], point_index)
                    for point_index in range(start[1], end[1] + step, step)
                ]
            else:
                # If a topology change places the boundaries on different
                # paths, retain the original element shape by following its
                # constituent points individually.
                current_points = [
                    trace_cache[starting_point][frame]
                    for starting_point in element["points"]
                ]

            current_run = []

            def finish_run():
                if len(current_run) >= 2:
                    run = np.asarray(current_run)
                    segment_blocks.append(
                        np.stack((run[:-1], run[1:]), axis=1)
                    )
                    segment_elements.extend(
                        [element_index] * (len(run) - 1)
                    )
                elif len(current_run) == 1:
                    point_blocks.append(current_run[0])
                    point_elements.append(element_index)

            for current_point in current_points:
                coordinate = point_coordinate(current_point)

                if coordinate is None:
                    finish_run()
                    current_run = []
                    continue

                if (
                    current_run
                    and np.array_equal(coordinate, current_run[-1])
                ):
                    continue
                current_run.append(coordinate)

            finish_run()

        if segment_blocks:
            segments = np.concatenate(segment_blocks)
        else:
            segments = np.empty((0, 2, 2))

        if point_blocks:
            points = np.asarray(point_blocks)
        else:
            points = np.empty((0, 2))

        data = {
            "segments": segments,
            "segment_elements": np.asarray(segment_elements, dtype=int),
            "points": points,
            "point_elements": np.asarray(point_elements, dtype=int),
        }
        frame_cache[frame] = data
        frame_cache.move_to_end(frame)
        while len(frame_cache) > cache_size:
            frame_cache.popitem(last=False)
        return data

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.09, right=0.82, bottom=0.18, top=0.92)

    background = ax.imshow(
        np.zeros((1, 1)),
        cmap=source_cmap,
        alpha=source_alpha,
        origin="upper",
        interpolation="nearest",
        visible=False,
        zorder=0,
    )

    initial_cmap = cmaps[initial_measurement]
    initial_norm = norms[initial_measurement]
    tube_lines = LineCollection(
        [],
        cmap=initial_cmap,
        norm=initial_norm,
        linewidths=linewidth,
        capstyle="round",
        zorder=2,
    )
    ax.add_collection(tube_lines)
    isolated_points = ax.scatter(
        [],
        [],
        c=np.array([]),
        s=max(4, linewidth * 4),
        cmap=initial_cmap,
        norm=initial_norm,
        zorder=2,
    )

    colorbar = fig.colorbar(
        scale_mappables[initial_measurement], ax=ax, pad=0.02
    )

    def colorbar_label(mode):
        label = f"Tube midpoint {mode}"
        if normalize:
            label += " (z-score)"
        return label.capitalize()

    colorbar.set_label(colorbar_label(initial_measurement))

    def image_shape(skel):
        shapes = []
        for attribute in ("skeleton_image", "source_image"):
            image = getattr(skel, attribute, None)
            if image is not None and np.ndim(image) >= 2:
                shapes.append(image.shape[:2])

        if shapes:
            return (
                max(shape[0] for shape in shapes),
                max(shape[1] for shape in shapes),
            )

        coordinates = np.asarray(skel.coordinates)
        return (
            int(np.max(coordinates[:, 0])) + 1,
            int(np.max(coordinates[:, 1])) + 1,
        )

    heights, widths = zip(*(image_shape(skel) for skel in skeletons))
    ax.set_xlim(-0.5, max(widths) - 0.5)
    ax.set_ylim(max(heights) - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

    slider_ax = fig.add_axes([0.14, 0.07, 0.50, 0.035])
    frame_slider = Slider(
        slider_ax,
        "Frame",
        0,
        max(1, n_frames - 1),
        valinit=0,
        valstep=1,
        valfmt="%d",
    )
    if n_frames == 1:
        frame_slider.set_active(False)

    checkbox_ax = fig.add_axes([0.66, 0.025, 0.19, 0.11])
    display_options = CheckButtons(
        checkbox_ax,
        ["Radial", "Source image"],
        [initial_measurement == "radial", show_source_image],
    )

    button_ax = fig.add_axes([0.86, 0.055, 0.10, 0.055])
    play_button = Button(button_ax, "Play")
    if n_frames == 1:
        play_button.set_active(False)

    def current_mode():
        return "radial" if display_options.get_status()[0] else "intensity"

    source_clim_cache = {}

    def update_background(frame):
        source_requested = display_options.get_status()[1]
        source_image = getattr(skeletons[frame], "source_image", None)
        source_visible = source_requested and source_image is not None
        background.set_visible(source_visible)

        if not source_visible:
            return source_requested, source_image

        source_image = np.asarray(source_image)
        if source_image.ndim not in (2, 3):
            raise ValueError(
                f"source_image at frame {frame} must be a 2D grayscale "
                "or 3D color image"
            )

        background.set_data(source_image)
        height, width = source_image.shape[:2]
        background.set_extent(
            (-0.5, width - 0.5, height - 0.5, -0.5)
        )

        if source_image.ndim == 2:
            if source_limits is not None:
                clim = source_limits
            elif frame in source_clim_cache:
                clim = source_clim_cache[frame]
            else:
                finite = source_image[np.isfinite(source_image)]
                if finite.size == 0:
                    clim = (0, 1)
                else:
                    vmin = float(np.min(finite))
                    vmax = float(np.max(finite))
                    if vmin == vmax:
                        margin = 0.5 if vmin == 0 else abs(vmin) * 0.01
                        vmin -= margin
                        vmax += margin
                    clim = (vmin, vmax)
                source_clim_cache[frame] = clim

            background.set_clim(*clim)

        return source_requested, source_image

    def update(_=None):
        frame = int(np.clip(frame_slider.val, 0, n_frames - 1))
        mode = current_mode()
        data = frame_data(frame)
        source_requested, source_image = update_background(frame)

        segment_values = display_values[mode][
            data["segment_elements"], frame
        ]
        point_values = display_values[mode][
            data["point_elements"], frame
        ]

        tube_lines.set_segments(data["segments"])
        tube_lines.set_array(np.ma.masked_invalid(segment_values))
        tube_lines.set_cmap(cmaps[mode])
        tube_lines.set_norm(norms[mode])

        isolated_points.set_offsets(data["points"])
        isolated_points.set_array(np.ma.masked_invalid(point_values))
        isolated_points.set_cmap(cmaps[mode])
        isolated_points.set_norm(norms[mode])

        colorbar.update_normal(scale_mappables[mode])
        colorbar.set_label(colorbar_label(mode))

        title = (
            f"Frame {frame} / {n_frames - 1} — "
            f"Tube-element {mode}"
        )
        title += " (normalized)" if normalize else " (raw)"
        if source_requested and source_image is None:
            title += " — no source image"
        ax.set_title(title)
        fig.canvas.draw_idle()

    interval = max(1, round(1000 / frames_per_second))
    timer = fig.canvas.new_timer(interval=interval)
    playing = False

    def stop_playback():
        nonlocal playing
        playing = False
        timer.stop()
        play_button.label.set_text("Play")
        fig.canvas.draw_idle()

    def advance_frame():
        frame = int(frame_slider.val)

        if frame >= n_frames - 1:
            if loop:
                frame_slider.set_val(0)
            else:
                stop_playback()
            return

        next_frame = frame + 1
        frame_slider.set_val(next_frame)
        if next_frame == n_frames - 1 and not loop:
            stop_playback()

    timer.add_callback(advance_frame)

    def toggle_playback(_event):
        nonlocal playing
        if n_frames == 1:
            return

        if playing:
            stop_playback()
            return

        if int(frame_slider.val) >= n_frames - 1:
            frame_slider.set_val(0)

        playing = True
        play_button.label.set_text("Pause")
        timer.start()
        fig.canvas.draw_idle()

    def close_viewer(_event):
        timer.stop()

    frame_slider.on_changed(update)
    display_options.on_clicked(update)
    play_button.on_clicked(toggle_playback)
    fig.canvas.mpl_connect("close_event", close_viewer)

    fig._skelseq_tube_element_controls = (
        frame_slider,
        display_options,
        play_button,
        timer,
        frame_cache,
    )
    fig._skelseq_tube_element_data = {
        "tube_elements": tube_elements,
        "tube_lengths": tube_lengths,
        "raw_values": raw_values,
        "display_values": display_values,
        "statistics": statistics,
        "traces": trace_cache,
        "limits": limits,
    }

    update()
    if autoplay and n_frames > 1:
        toggle_playback(None)
    plt.show()

    return fig, ax, frame_slider, display_options, play_button


# =============================================================================
# SkelSeq Hilbert amplitude and phase viewers
# =============================================================================

_HILBERT_ATTRIBUTES = {
    "intensity_amplitude": "hilbert_intensity_amplitude",
    "intensity_angle": "hilbert_intensity_angle",
    "radial_amplitude": "hilbert_radial_amplitude",
    "radial_angle": "hilbert_radial_angle",
}

# Same display modes, read from the output of SkelSeq.hilbert_detrend_intensities().
_HILBERT_DETREND_ATTRIBUTES = {
    "intensity_amplitude": "hilbert_detrend_intensity_amplitude",
    "intensity_angle": "hilbert_detrend_intensity_angle",
    "radial_amplitude": "hilbert_detrend_radial_amplitude",
    "radial_angle": "hilbert_detrend_radial_angle",
}


def _hilbert_data_maps(skelseq, attributes=_HILBERT_ATTRIBUTES):
    """Return and validate the four point-indexed Hilbert dictionaries.

    ``attributes`` maps each display mode to the SkelSeq attribute holding it:
    ``_HILBERT_ATTRIBUTES`` (plain) or ``_HILBERT_DETREND_ATTRIBUTES``.
    """
    data_maps = {}

    for mode, attribute in attributes.items():
        if not hasattr(skelseq, attribute):
            method = (
                "hilbert_detrend_intensities()"
                if attribute.startswith("hilbert_detrend_")
                else "hilbert_intensities()"
            )
            raise AttributeError(
                f"SkelSeq has no {attribute}; run skelseq.{method} first"
            )

        data_map = getattr(skelseq, attribute)
        if not hasattr(data_map, "keys") or not hasattr(data_map, "__getitem__"):
            raise TypeError(f"skelseq.{attribute} must be dictionary-like")
        data_maps[mode] = data_map

    return data_maps


def _hilbert_point_series(data_maps, points, n_frames,
                          attributes=_HILBERT_ATTRIBUTES):
    """Collect Hilbert series in a common point and frame layout.

    A series may end before the skeleton sequence when its point becomes
    invalid. In that case, pad only the missing trailing frames with NaN so
    the existing values retain their original frame numbers. ``attributes``
    is only used to name the source dictionary in error messages.
    """
    series_by_mode = {}

    for mode, data_map in data_maps.items():
        attribute = attributes[mode]
        ordered_series = []

        for point in points:
            try:
                series = data_map[point]
            except (KeyError, TypeError):
                ordered_series.append(None)
                continue

            try:
                series = np.asarray(series, dtype=float)
            except (TypeError, ValueError):
                raise ValueError(
                    f"skelseq.{attribute}[{point}] must be numeric"
                ) from None

            if series.ndim != 1:
                raise ValueError(
                    f"skelseq.{attribute}[{point}] must be a one-dimensional "
                    "time series"
                )

            if len(series) > n_frames:
                raise ValueError(
                    f"skelseq.{attribute}[{point}] has length {len(series)}, "
                    f"which exceeds the SkelSeq length of {n_frames}"
                )

            if len(series) < n_frames:
                padded_series = np.full(n_frames, np.nan, dtype=float)
                padded_series[:len(series)] = series
                series = padded_series

            ordered_series.append(series)

        series_by_mode[mode] = ordered_series

    return series_by_mode


def _hilbert_trace_positions(skelseq, points):
    """Trace starting points into a compact ``(point, frame, 2)`` array."""
    skeletons = skelseq.seq
    n_frames = len(skeletons)
    trace_function = getattr(skelseq, "trace_point", None)

    if not callable(trace_function):
        raise AttributeError("SkelSeq has no callable trace_point method")

    path_lengths = [
        [
            len(skel.path_coordinates(path_index))
            for path_index in range(skel.n_paths)
        ]
        for skel in skeletons
    ]
    traces = np.full((len(points), n_frames, 2), -1, dtype=np.int32)

    def trace_value(trace, frame):
        if hasattr(trace, "get"):
            return trace.get(frame)
        try:
            return trace[frame]
        except (IndexError, KeyError, TypeError):
            return None

    for point_number, starting_point in enumerate(points):
        try:
            trace = trace_function(starting_point)
        except Exception as error:
            raise RuntimeError(
                f"trace_point failed for starting point {starting_point}"
            ) from error

        for frame in range(n_frames):
            current_point = _normalize_point(trace_value(trace, frame))
            if current_point is None:
                continue

            path_index, point_index = current_point
            if path_index >= len(path_lengths[frame]):
                continue
            if point_index >= path_lengths[frame][path_index]:
                continue

            traces[point_number, frame] = current_point

    return traces


def _hilbert_mode(measurement, component):
    """Construct one of the four internal Hilbert display-mode names."""
    return f"{measurement}_{component}"


def _hilbert_mode_label(mode, normalized_amplitude=False, detrended=False):
    """Create a readable colorbar/title label for a Hilbert display mode."""
    measurement, component = mode.split("_", 1)
    label = f"{'detrended ' if detrended else ''}Hilbert {measurement} {component}"

    if component == "angle":
        label += " (radians)"
    elif normalized_amplitude:
        label += " (z-score)"

    return label[0].upper() + label[1:]


def _hilbert_data_limits(series, supplied_limits, name):
    """Find finite display limits across a collection of time series."""
    if supplied_limits is not None:
        vmin, vmax = supplied_limits
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin >= vmax:
            raise ValueError(
                f"{name} limits must be finite and satisfy vmin < vmax"
            )
        return float(vmin), float(vmax)

    vmin = np.inf
    vmax = -np.inf

    for values in series:
        if values is None:
            continue
        finite = values[np.isfinite(values)]
        if finite.size:
            vmin = min(vmin, float(np.min(finite)))
            vmax = max(vmax, float(np.max(finite)))

    if not np.isfinite(vmin):
        raise ValueError(f"No finite {name} values were found")

    if vmin == vmax:
        margin = 0.5 if vmin == 0 else abs(vmin) * 0.01
        vmin -= margin
        vmax += margin

    return vmin, vmax


def _hilbert_array_limits(values, supplied_limits, name, symmetric=False):
    """Find display limits in a prepared element-by-frame array."""
    if supplied_limits is not None:
        vmin, vmax = supplied_limits
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin >= vmax:
            raise ValueError(
                f"{name} limits must be finite and satisfy vmin < vmax"
            )
        return float(vmin), float(vmax)

    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError(f"No finite {name} values were found")

    vmin = float(np.min(finite))
    vmax = float(np.max(finite))

    if symmetric:
        largest = max(abs(vmin), abs(vmax))
        if largest == 0:
            largest = 1
        return -largest, largest

    if vmin == vmax:
        margin = 0.5 if vmin == 0 else abs(vmin) * 0.01
        vmin -= margin
        vmax += margin

    return vmin, vmax


def _hilbert_segment_values(values, circular=False):
    """Assign endpoint measurements to the intervening line segments."""
    left = values[:-1]
    right = values[1:]
    left_finite = np.isfinite(left)
    right_finite = np.isfinite(right)
    result = np.full(len(left), np.nan)

    both = left_finite & right_finite
    if circular and np.any(both):
        vectors = np.exp(1j * left[both]) + np.exp(1j * right[both])
        defined = np.abs(vectors) > 1e-12
        combined = np.full(np.count_nonzero(both), np.nan)
        combined[defined] = np.angle(vectors[defined])
        result[both] = combined
    elif np.any(both):
        result[both] = (left[both] + right[both]) / 2

    result[left_finite & ~right_finite] = left[left_finite & ~right_finite]
    result[right_finite & ~left_finite] = right[
        right_finite & ~left_finite
    ]
    return result


def _hilbert_image_shape(skel):
    """Return a frame extent from its stored image or node coordinates."""
    shapes = []
    for attribute in ("skeleton_image", "source_image"):
        image = getattr(skel, attribute, None)
        if image is not None and np.ndim(image) >= 2:
            shapes.append(image.shape[:2])

    if shapes:
        return (
            max(shape[0] for shape in shapes),
            max(shape[1] for shape in shapes),
        )

    coordinates = np.asarray(skel.coordinates)
    return (
        int(np.max(coordinates[:, 0])) + 1,
        int(np.max(coordinates[:, 1])) + 1,
    )


def visualize_skelseq_hilbert(
    skelseq,
    initial_measurement="intensity",
    initial_component="amplitude",
    figsize=(10, 8),
    linewidth=2,
    intensity_amplitude_cmap=None,
    radial_amplitude_cmap="viridis",
    angle_cmap="twilight",
    intensity_amplitude_limits=None,
    radial_amplitude_limits=None,
    angle_limits=(-np.pi, np.pi),
    show_source_image=False,
    source_cmap="gray",
    source_alpha=0.65,
    source_limits=None,
    frames_per_second=5,
    loop=False,
    autoplay=False,
    cache_size=8,
    detrended=True,
):
    """View pointwise Hilbert amplitude or phase across a SkelSeq.

    By default this shows the detrended Hilbert data made by
    ``skelseq.hilbert_detrend_intensities()``, read from
    ``hilbert_detrend_intensity_amplitude``, ``hilbert_detrend_intensity_angle``,
    ``hilbert_detrend_radial_amplitude``, and ``hilbert_detrend_radial_angle``.
    With ``detrended=False`` it shows the plain data made by
    ``skelseq.hilbert_intensities()`` instead, read from
    ``hilbert_intensity_amplitude``, ``hilbert_intensity_angle``,
    ``hilbert_radial_amplitude``, and ``hilbert_radial_angle``.

    Either way, the four dictionaries' keys are
    ``(path, point_index)`` labels on the first skeleton and their values are
    one-dimensional arrays beginning at frame zero. A series may be shorter
    than the skeleton sequence if its point disappears; the missing trailing
    frames are displayed transparently. ``skelseq.trace_point`` supplies the
    location at which each starting point is drawn in later frames.

    Angle values are interpreted as radians and wrapped to ``[-pi, pi]`` for
    display. Adjacent phase values and multiple starting points that reach the
    same current point are combined using circular means rather than ordinary
    arithmetic means. Amplitude scales are independent for intensity and
    radius. Every one of the four modes retains its own colorbar zoom.

    Parameters
    ----------
    skelseq
        SkelSeq containing skeleton frames, the four Hilbert dictionaries, and
        a callable ``trace_point(point)`` method.
    initial_measurement : {"intensity", "radial"}
        Measurement shown when the viewer opens.
    initial_component : {"amplitude", "angle"}
        Hilbert component shown when the viewer opens.
    figsize
        Matplotlib figure size in inches.
    linewidth
        Width of the colored skeleton paths, in points.
    intensity_amplitude_cmap, radial_amplitude_cmap
        Colormaps for the two amplitude modes. ``None`` selects the custom
        purple-blue-yellow-red intensity map.
    angle_cmap
        Circular colormap used for both phase-angle modes.
    intensity_amplitude_limits, radial_amplitude_limits
        Optional independent ``(minimum, maximum)`` amplitude limits.
    angle_limits
        Initial phase limits, normally ``(-pi, pi)``. Separate norm objects
        allow intensity and radial phase zooms to persist independently.
    show_source_image
        Initial state of the source-image checkbox.
    source_cmap
        Colormap used for grayscale source images.
    source_alpha
        Source-image opacity from 0 to 1.
    source_limits
        Optional ``(minimum, maximum)`` limits for grayscale source images.
    frames_per_second
        Autoplay rate.
    loop
        If true, autoplay returns to frame zero after the final frame.
    autoplay
        If true, playback starts when the viewer opens.
    cache_size
        Maximum number of prepared display frames retained in memory.
    detrended
        If true (default), show the detrended Hilbert data from
        ``hilbert_detrend_intensities()``. If false, show the plain data from
        ``hilbert_intensities()``.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Created figure. Prepared points, traces, series, limits, and which
        data set was shown (``"detrended"``) are stored on
        ``fig._skelseq_hilbert_data``.
    ax : matplotlib.axes.Axes
        Skeleton display axes.
    frame_slider : matplotlib.widgets.Slider
        Integer frame selector.
    display_options : matplotlib.widgets.CheckButtons
        Radial, angle, and source-image toggles.
    play_button : matplotlib.widgets.Button
        Play/pause control.
    """
    skeletons = skelseq.seq
    n_frames = len(skeletons)

    if n_frames == 0:
        raise ValueError("skelseq.seq must contain at least one skeleton")
    if initial_measurement not in ("intensity", "radial"):
        raise ValueError(
            "initial_measurement must be 'intensity' or 'radial'"
        )
    if initial_component not in ("amplitude", "angle"):
        raise ValueError(
            "initial_component must be 'amplitude' or 'angle'"
        )
    if frames_per_second <= 0:
        raise ValueError("frames_per_second must be greater than zero")
    if cache_size < 1:
        raise ValueError("cache_size must be at least 1")
    if not 0 <= source_alpha <= 1:
        raise ValueError("source_alpha must be between 0 and 1")

    if source_limits is not None:
        source_vmin, source_vmax = source_limits
        if (
            not np.isfinite(source_vmin)
            or not np.isfinite(source_vmax)
            or source_vmin >= source_vmax
        ):
            raise ValueError(
                "source_limits must contain finite values with vmin < vmax"
            )

    angle_vmin, angle_vmax = angle_limits
    if (
        not np.isfinite(angle_vmin)
        or not np.isfinite(angle_vmax)
        or angle_vmin >= angle_vmax
    ):
        raise ValueError(
            "angle_limits must contain finite values with vmin < vmax"
        )

    attributes = _HILBERT_DETREND_ATTRIBUTES if detrended else _HILBERT_ATTRIBUTES
    data_maps = _hilbert_data_maps(skelseq, attributes)
    starting_points = set()
    for data_map in data_maps.values():
        for point in data_map.keys():
            normalized = _normalize_point(point)
            if normalized is None:
                raise ValueError(
                    f"Invalid Hilbert dictionary point key: {point!r}"
                )
            starting_points.add(normalized)

    starting_points = sorted(starting_points)
    if not starting_points:
        raise ValueError("The Hilbert dictionaries contain no starting points")

    first_skeleton = skeletons[0]
    first_path_lengths = [
        len(first_skeleton.path_coordinates(path_index))
        for path_index in range(first_skeleton.n_paths)
    ]
    for path_index, point_index in starting_points:
        if path_index >= len(first_path_lengths):
            raise ValueError(
                f"Hilbert point {(path_index, point_index)} has an invalid "
                "first-frame path index"
            )
        if point_index >= first_path_lengths[path_index]:
            raise ValueError(
                f"Hilbert point {(path_index, point_index)} has an invalid "
                "first-frame point index"
            )

    series_by_mode = _hilbert_point_series(
        data_maps, starting_points, n_frames, attributes
    )
    trace_positions = _hilbert_trace_positions(skelseq, starting_points)

    limits = {
        "intensity_amplitude": _hilbert_data_limits(
            series_by_mode["intensity_amplitude"],
            intensity_amplitude_limits,
            "intensity amplitude",
        ),
        "radial_amplitude": _hilbert_data_limits(
            series_by_mode["radial_amplitude"],
            radial_amplitude_limits,
            "radial amplitude",
        ),
        "intensity_angle": (float(angle_vmin), float(angle_vmax)),
        "radial_angle": (float(angle_vmin), float(angle_vmax)),
    }
    norms = {
        mode: Normalize(vmin=vmin, vmax=vmax)
        for mode, (vmin, vmax) in limits.items()
    }

    if intensity_amplitude_cmap is None:
        intensity_cmap = LinearSegmentedColormap.from_list(
            "hilbert_intensity_amplitude",
            ["purple", "deepskyblue", "yellow", "red"],
        )
    else:
        intensity_cmap = plt.get_cmap(intensity_amplitude_cmap).copy()

    cmaps = {
        "intensity_amplitude": intensity_cmap,
        "radial_amplitude": plt.get_cmap(radial_amplitude_cmap).copy(),
        "intensity_angle": plt.get_cmap(angle_cmap).copy(),
        "radial_angle": plt.get_cmap(angle_cmap).copy(),
    }
    for cmap in cmaps.values():
        cmap.set_bad((0, 0, 0, 0))

    scale_mappables = {
        mode: ScalarMappable(norm=norms[mode], cmap=cmaps[mode])
        for mode in _HILBERT_ATTRIBUTES
    }

    frame_cache = OrderedDict()

    def frame_data(frame):
        if frame in frame_cache:
            frame_cache.move_to_end(frame)
            return frame_cache[frame]

        # Several first-frame points can merge onto one current point. Store
        # sums and counts for amplitudes and complex unit-vector sums for phase.
        accumulators = {mode: {} for mode in _HILBERT_ATTRIBUTES}

        for point_number in range(len(starting_points)):
            path_index, point_index = trace_positions[point_number, frame]
            if path_index < 0:
                continue
            current_point = (int(path_index), int(point_index))

            for mode in _HILBERT_ATTRIBUTES:
                series = series_by_mode[mode][point_number]
                if series is None:
                    continue
                value = series[frame]
                if not np.isfinite(value):
                    continue

                total, count = accumulators[mode].get(
                    current_point, (0, 0)
                )
                if mode.endswith("_angle"):
                    total += np.exp(1j * value)
                else:
                    total += value
                accumulators[mode][current_point] = (total, count + 1)

        current_values = {mode: {} for mode in _HILBERT_ATTRIBUTES}
        for mode in _HILBERT_ATTRIBUTES:
            circular = mode.endswith("_angle")
            for point, (total, count) in accumulators[mode].items():
                if circular:
                    if abs(total) > 1e-12:
                        current_values[mode][point] = np.angle(total)
                else:
                    current_values[mode][point] = total / count

        segment_blocks = []
        segment_values = {mode: [] for mode in _HILBERT_ATTRIBUTES}
        point_blocks = []
        point_values = {mode: [] for mode in _HILBERT_ATTRIBUTES}
        skel = skeletons[frame]

        for path_index in range(skel.n_paths):
            coordinates = np.asarray(skel.path_coordinates(path_index))
            if coordinates.ndim != 2 or coordinates.shape[1] != 2:
                raise ValueError(
                    "This viewer supports skeletons with 2D coordinates only"
                )

            xy = coordinates[:, ::-1]
            values = {
                mode: np.array([
                    current_values[mode].get(
                        (path_index, point_index), np.nan
                    )
                    for point_index in range(len(coordinates))
                ])
                for mode in _HILBERT_ATTRIBUTES
            }

            if len(coordinates) == 1:
                point_blocks.append(xy)
                for mode in _HILBERT_ATTRIBUTES:
                    point_values[mode].append(values[mode])
                continue
            if len(coordinates) < 2:
                continue

            segment_blocks.append(
                np.stack((xy[:-1], xy[1:]), axis=1)
            )
            for mode in _HILBERT_ATTRIBUTES:
                segment_values[mode].append(
                    _hilbert_segment_values(
                        values[mode], circular=mode.endswith("_angle")
                    )
                )

        data = {
            "segments": (
                np.concatenate(segment_blocks)
                if segment_blocks else np.empty((0, 2, 2))
            ),
            "points": (
                np.concatenate(point_blocks)
                if point_blocks else np.empty((0, 2))
            ),
            "segment_values": {
                mode: (
                    np.ma.masked_invalid(np.concatenate(segment_values[mode]))
                    if segment_values[mode] else np.ma.array([])
                )
                for mode in _HILBERT_ATTRIBUTES
            },
            "point_values": {
                mode: (
                    np.ma.masked_invalid(np.concatenate(point_values[mode]))
                    if point_values[mode] else np.ma.array([])
                )
                for mode in _HILBERT_ATTRIBUTES
            },
        }

        frame_cache[frame] = data
        frame_cache.move_to_end(frame)
        while len(frame_cache) > cache_size:
            frame_cache.popitem(last=False)
        return data

    initial_mode = _hilbert_mode(
        initial_measurement, initial_component
    )
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.09, right=0.82, bottom=0.18, top=0.92)

    background = ax.imshow(
        np.zeros((1, 1)),
        cmap=source_cmap,
        alpha=source_alpha,
        origin="upper",
        interpolation="nearest",
        visible=False,
        zorder=0,
    )
    skeleton_lines = LineCollection(
        [],
        cmap=cmaps[initial_mode],
        norm=norms[initial_mode],
        linewidths=linewidth,
        capstyle="round",
        zorder=2,
    )
    ax.add_collection(skeleton_lines)
    isolated_points = ax.scatter(
        [],
        [],
        c=np.array([]),
        s=max(4, linewidth * 4),
        cmap=cmaps[initial_mode],
        norm=norms[initial_mode],
        zorder=2,
    )
    colorbar = fig.colorbar(
        scale_mappables[initial_mode], ax=ax, pad=0.02
    )
    colorbar.set_label(_hilbert_mode_label(initial_mode, detrended=detrended))

    heights, widths = zip(*(_hilbert_image_shape(s) for s in skeletons))
    ax.set_xlim(-0.5, max(widths) - 0.5)
    ax.set_ylim(max(heights) - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

    slider_ax = fig.add_axes([0.14, 0.07, 0.50, 0.035])
    frame_slider = Slider(
        slider_ax,
        "Frame",
        0,
        max(1, n_frames - 1),
        valinit=0,
        valstep=1,
        valfmt="%d",
    )
    if n_frames == 1:
        frame_slider.set_active(False)

    checkbox_ax = fig.add_axes([0.66, 0.012, 0.19, 0.145])
    display_options = CheckButtons(
        checkbox_ax,
        ["Radial", "Angle", "Source image"],
        [
            initial_measurement == "radial",
            initial_component == "angle",
            show_source_image,
        ],
    )

    button_ax = fig.add_axes([0.86, 0.055, 0.10, 0.055])
    play_button = Button(button_ax, "Play")
    if n_frames == 1:
        play_button.set_active(False)

    def current_mode():
        statuses = display_options.get_status()
        measurement = "radial" if statuses[0] else "intensity"
        component = "angle" if statuses[1] else "amplitude"
        return _hilbert_mode(measurement, component)

    source_clim_cache = {}

    def update_background(frame):
        source_requested = display_options.get_status()[2]
        source_image = getattr(skeletons[frame], "source_image", None)
        source_visible = source_requested and source_image is not None
        background.set_visible(source_visible)

        if not source_visible:
            return source_requested, source_image

        source_image = np.asarray(source_image)
        if source_image.ndim not in (2, 3):
            raise ValueError(
                f"source_image at frame {frame} must be a 2D grayscale "
                "or 3D color image"
            )

        background.set_data(source_image)
        height, width = source_image.shape[:2]
        background.set_extent((-0.5, width - 0.5, height - 0.5, -0.5))

        if source_image.ndim == 2:
            if source_limits is not None:
                clim = source_limits
            elif frame in source_clim_cache:
                clim = source_clim_cache[frame]
            else:
                finite = source_image[np.isfinite(source_image)]
                if finite.size == 0:
                    clim = (0, 1)
                else:
                    vmin = float(np.min(finite))
                    vmax = float(np.max(finite))
                    if vmin == vmax:
                        margin = 0.5 if vmin == 0 else abs(vmin) * 0.01
                        vmin -= margin
                        vmax += margin
                    clim = (vmin, vmax)
                source_clim_cache[frame] = clim
            background.set_clim(*clim)

        return source_requested, source_image

    def update(_=None):
        frame = int(np.clip(frame_slider.val, 0, n_frames - 1))
        mode = current_mode()
        data = frame_data(frame)
        source_requested, source_image = update_background(frame)

        skeleton_lines.set_segments(data["segments"])
        skeleton_lines.set_array(data["segment_values"][mode])
        skeleton_lines.set_cmap(cmaps[mode])
        skeleton_lines.set_norm(norms[mode])

        isolated_points.set_offsets(data["points"])
        isolated_points.set_array(data["point_values"][mode])
        isolated_points.set_cmap(cmaps[mode])
        isolated_points.set_norm(norms[mode])

        colorbar.update_normal(scale_mappables[mode])
        label = _hilbert_mode_label(mode, detrended=detrended)
        colorbar.set_label(label)
        title = f"Frame {frame} / {n_frames - 1} — {label}"
        if source_requested and source_image is None:
            title += " — no source image"
        ax.set_title(title)
        fig.canvas.draw_idle()

    interval = max(1, round(1000 / frames_per_second))
    timer = fig.canvas.new_timer(interval=interval)
    playing = False

    def stop_playback():
        nonlocal playing
        playing = False
        timer.stop()
        play_button.label.set_text("Play")
        fig.canvas.draw_idle()

    def advance_frame():
        frame = int(frame_slider.val)
        if frame >= n_frames - 1:
            if loop:
                frame_slider.set_val(0)
            else:
                stop_playback()
            return

        next_frame = frame + 1
        frame_slider.set_val(next_frame)
        if next_frame == n_frames - 1 and not loop:
            stop_playback()

    timer.add_callback(advance_frame)

    def toggle_playback(_event):
        nonlocal playing
        if n_frames == 1:
            return
        if playing:
            stop_playback()
            return
        if int(frame_slider.val) >= n_frames - 1:
            frame_slider.set_val(0)

        playing = True
        play_button.label.set_text("Pause")
        timer.start()
        fig.canvas.draw_idle()

    def close_viewer(_event):
        timer.stop()

    frame_slider.on_changed(update)
    display_options.on_clicked(update)
    play_button.on_clicked(toggle_playback)
    fig.canvas.mpl_connect("close_event", close_viewer)

    fig._skelseq_hilbert_controls = (
        frame_slider,
        display_options,
        play_button,
        timer,
        frame_cache,
    )
    fig._skelseq_hilbert_data = {
        "detrended": detrended,
        "starting_points": starting_points,
        "series": series_by_mode,
        "traces": trace_positions,
        "limits": limits,
    }

    update()
    if autoplay and n_frames > 1:
        toggle_playback(None)
    plt.show()
    return fig, ax, frame_slider, display_options, play_button


def visualize_skelseq_tube_elements_hilbert(
    skelseq,
    tube_length,
    normalize_amplitude=False,
    initial_measurement="intensity",
    initial_component="amplitude",
    split_function=None,
    figsize=(10, 8),
    linewidth=3,
    intensity_amplitude_cmap=None,
    radial_amplitude_cmap="viridis",
    normalized_amplitude_cmap="coolwarm",
    angle_cmap="twilight",
    intensity_amplitude_limits=None,
    radial_amplitude_limits=None,
    angle_limits=(-np.pi, np.pi),
    show_source_image=False,
    source_cmap="gray",
    source_alpha=0.65,
    source_limits=None,
    frames_per_second=5,
    loop=False,
    autoplay=False,
    cache_size=8,
):
    """View midpoint Hilbert data across traced tube elements.

    ``generate_all_splits`` defines the elements on the first skeleton. Each
    element is colored using the Hilbert time series belonging to its original
    midpoint, while its boundaries and constituent points are traced through
    the sequence. This mirrors ``visualize_skelseq_tube_elements`` but adds an
    amplitude/angle toggle and reads the four Hilbert dictionaries from the
    SkelSeq itself.

    A midpoint series may be shorter than the skeleton sequence when that
    point disappears. Its missing trailing frames are treated as unavailable
    rather than as zeros.

    When ``normalize_amplitude=True``, each element's intensity-amplitude and
    radial-amplitude series is independently converted to z-scores. Phase is
    circular and therefore is never z-score normalized.

    Parameters
    ----------
    skelseq
        SkelSeq containing skeleton frames, the four Hilbert dictionaries, and
        a callable ``trace_point(point)`` method.
    tube_length
        Positive target length passed to ``generate_all_splits``.
    normalize_amplitude
        If true, z-score every tube element's amplitude series independently.
        Phase-angle series remain in radians.
    initial_measurement : {"intensity", "radial"}
        Measurement shown when the viewer opens.
    initial_component : {"amplitude", "angle"}
        Hilbert component shown when the viewer opens.
    split_function
        Optional tube-splitting callable. If omitted, the existing lookup for
        ``generate_all_splits`` is used.
    figsize
        Matplotlib figure size in inches.
    linewidth
        Width of tube-element paths, in points.
    intensity_amplitude_cmap, radial_amplitude_cmap
        Colormaps used for raw amplitude modes.
    normalized_amplitude_cmap
        Diverging colormap used for normalized amplitude modes.
    angle_cmap
        Circular colormap used for phase-angle modes.
    intensity_amplitude_limits, radial_amplitude_limits
        Optional independent amplitude limits, applying to raw data or
        z-scores according to ``normalize_amplitude``.
    angle_limits
        Initial phase limits, normally ``(-pi, pi)``.
    show_source_image
        Initial state of the source-image checkbox.
    source_cmap
        Colormap used for grayscale source images.
    source_alpha
        Source-image opacity from 0 to 1.
    source_limits
        Optional ``(minimum, maximum)`` limits for grayscale source images.
    frames_per_second
        Autoplay rate.
    loop
        If true, autoplay returns to frame zero after the final frame.
    autoplay
        If true, playback starts when the viewer opens.
    cache_size
        Maximum number of prepared geometry frames retained in memory.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Created figure. Tube definitions, traces, Hilbert values, statistics,
        and limits are stored on ``fig._skelseq_tube_hilbert_data``.
    ax : matplotlib.axes.Axes
        Skeleton display axes.
    frame_slider : matplotlib.widgets.Slider
        Integer frame selector.
    display_options : matplotlib.widgets.CheckButtons
        Radial, angle, and source-image toggles.
    play_button : matplotlib.widgets.Button
        Play/pause control.
    """
    skeletons = skelseq.seq
    n_frames = len(skeletons)

    if n_frames == 0:
        raise ValueError("skelseq.seq must contain at least one skeleton")
    if not np.isfinite(tube_length) or tube_length <= 0:
        raise ValueError("tube_length must be a finite positive number")
    if initial_measurement not in ("intensity", "radial"):
        raise ValueError(
            "initial_measurement must be 'intensity' or 'radial'"
        )
    if initial_component not in ("amplitude", "angle"):
        raise ValueError(
            "initial_component must be 'amplitude' or 'angle'"
        )
    if frames_per_second <= 0:
        raise ValueError("frames_per_second must be greater than zero")
    if cache_size < 1:
        raise ValueError("cache_size must be at least 1")
    if not 0 <= source_alpha <= 1:
        raise ValueError("source_alpha must be between 0 and 1")

    if source_limits is not None:
        source_vmin, source_vmax = source_limits
        if (
            not np.isfinite(source_vmin)
            or not np.isfinite(source_vmax)
            or source_vmin >= source_vmax
        ):
            raise ValueError(
                "source_limits must contain finite values with vmin < vmax"
            )

    angle_vmin, angle_vmax = angle_limits
    if (
        not np.isfinite(angle_vmin)
        or not np.isfinite(angle_vmax)
        or angle_vmin >= angle_vmax
    ):
        raise ValueError(
            "angle_limits must contain finite values with vmin < vmax"
        )

    data_maps = _hilbert_data_maps(skelseq)
    split_function = _find_split_function(split_function)
    tube_elements, tube_lengths = _make_tube_elements(
        skeletons[0], tube_length, split_function
    )

    all_element_points = []
    seen_points = set()
    for element in tube_elements:
        for point in element["points"]:
            if point not in seen_points:
                seen_points.add(point)
                all_element_points.append(point)

    trace_positions = _hilbert_trace_positions(
        skelseq, all_element_points
    )
    trace_index = {
        point: index for index, point in enumerate(all_element_points)
    }

    midpoint_points = [element["midpoint"] for element in tube_elements]
    midpoint_series = _hilbert_point_series(
        data_maps, midpoint_points, n_frames
    )

    raw_values = {
        mode: np.full((len(tube_elements), n_frames), np.nan)
        for mode in _HILBERT_ATTRIBUTES
    }
    for mode in _HILBERT_ATTRIBUTES:
        for element_index, series in enumerate(midpoint_series[mode]):
            if series is None:
                continue
            if mode.endswith("_angle"):
                raw_values[mode][element_index] = np.angle(np.exp(1j * series))
            else:
                raw_values[mode][element_index] = series

    display_values = dict(raw_values)
    statistics = {}
    for mode in ("intensity_amplitude", "radial_amplitude"):
        if normalize_amplitude:
            values, means, standard_deviations = _normalize_element_values(
                raw_values[mode]
            )
            display_values[mode] = values
            statistics[mode] = {
                "mean": means,
                "standard_deviation": standard_deviations,
            }

    limits = {
        "intensity_amplitude": _hilbert_array_limits(
            display_values["intensity_amplitude"],
            intensity_amplitude_limits,
            "intensity amplitude",
            symmetric=normalize_amplitude,
        ),
        "radial_amplitude": _hilbert_array_limits(
            display_values["radial_amplitude"],
            radial_amplitude_limits,
            "radial amplitude",
            symmetric=normalize_amplitude,
        ),
        "intensity_angle": (float(angle_vmin), float(angle_vmax)),
        "radial_angle": (float(angle_vmin), float(angle_vmax)),
    }
    norms = {
        mode: Normalize(vmin=vmin, vmax=vmax)
        for mode, (vmin, vmax) in limits.items()
    }

    if normalize_amplitude:
        intensity_cmap = plt.get_cmap(normalized_amplitude_cmap).copy()
        radial_cmap = plt.get_cmap(normalized_amplitude_cmap).copy()
    else:
        if intensity_amplitude_cmap is None:
            intensity_cmap = LinearSegmentedColormap.from_list(
                "tube_hilbert_intensity_amplitude",
                ["purple", "deepskyblue", "yellow", "red"],
            )
        else:
            intensity_cmap = plt.get_cmap(
                intensity_amplitude_cmap
            ).copy()
        radial_cmap = plt.get_cmap(radial_amplitude_cmap).copy()

    cmaps = {
        "intensity_amplitude": intensity_cmap,
        "radial_amplitude": radial_cmap,
        "intensity_angle": plt.get_cmap(angle_cmap).copy(),
        "radial_angle": plt.get_cmap(angle_cmap).copy(),
    }
    for cmap in cmaps.values():
        cmap.set_bad((0, 0, 0, 0))

    scale_mappables = {
        mode: ScalarMappable(norm=norms[mode], cmap=cmaps[mode])
        for mode in _HILBERT_ATTRIBUTES
    }
    frame_cache = OrderedDict()

    def traced(point, frame):
        path_index, point_index = trace_positions[trace_index[point], frame]
        if path_index < 0:
            return None
        return int(path_index), int(point_index)

    def frame_data(frame):
        if frame in frame_cache:
            frame_cache.move_to_end(frame)
            return frame_cache[frame]

        segment_blocks = []
        segment_elements = []
        point_blocks = []
        point_elements = []
        current_paths = {}

        def point_coordinate(point):
            if point is None:
                return None
            path_index, point_index = point
            if path_index not in current_paths:
                current_paths[path_index] = np.asarray(
                    skeletons[frame].path_coordinates(path_index)
                )
            return current_paths[path_index][point_index][::-1]

        for element_index, element in enumerate(tube_elements):
            start = traced(element["start_point"], frame)
            end = traced(element["end_point"], frame)
            midpoint = traced(element["midpoint"], frame)

            if (
                start is not None
                and end is not None
                and midpoint is not None
                and start[0] == end[0] == midpoint[0]
                and min(start[1], end[1]) <= midpoint[1]
                and midpoint[1] <= max(start[1], end[1])
            ):
                step = 1 if start[1] <= end[1] else -1
                current_points = [
                    (start[0], point_index)
                    for point_index in range(start[1], end[1] + step, step)
                ]
            else:
                current_points = [
                    traced(point, frame) for point in element["points"]
                ]

            current_run = []

            def finish_run():
                if len(current_run) >= 2:
                    run = np.asarray(current_run)
                    segment_blocks.append(
                        np.stack((run[:-1], run[1:]), axis=1)
                    )
                    segment_elements.extend(
                        [element_index] * (len(run) - 1)
                    )
                elif len(current_run) == 1:
                    point_blocks.append(current_run[0])
                    point_elements.append(element_index)

            for current_point in current_points:
                coordinate = point_coordinate(current_point)
                if coordinate is None:
                    finish_run()
                    current_run = []
                    continue
                if (
                    current_run
                    and np.array_equal(coordinate, current_run[-1])
                ):
                    continue
                current_run.append(coordinate)
            finish_run()

        data = {
            "segments": (
                np.concatenate(segment_blocks)
                if segment_blocks else np.empty((0, 2, 2))
            ),
            "segment_elements": np.asarray(segment_elements, dtype=int),
            "points": (
                np.asarray(point_blocks) if point_blocks else np.empty((0, 2))
            ),
            "point_elements": np.asarray(point_elements, dtype=int),
        }

        frame_cache[frame] = data
        frame_cache.move_to_end(frame)
        while len(frame_cache) > cache_size:
            frame_cache.popitem(last=False)
        return data

    initial_mode = _hilbert_mode(
        initial_measurement, initial_component
    )
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.09, right=0.82, bottom=0.18, top=0.92)

    background = ax.imshow(
        np.zeros((1, 1)),
        cmap=source_cmap,
        alpha=source_alpha,
        origin="upper",
        interpolation="nearest",
        visible=False,
        zorder=0,
    )
    tube_lines = LineCollection(
        [],
        cmap=cmaps[initial_mode],
        norm=norms[initial_mode],
        linewidths=linewidth,
        capstyle="round",
        zorder=2,
    )
    ax.add_collection(tube_lines)
    isolated_points = ax.scatter(
        [],
        [],
        c=np.array([]),
        s=max(4, linewidth * 4),
        cmap=cmaps[initial_mode],
        norm=norms[initial_mode],
        zorder=2,
    )
    colorbar = fig.colorbar(
        scale_mappables[initial_mode], ax=ax, pad=0.02
    )
    colorbar.set_label(
        _hilbert_mode_label(initial_mode, normalize_amplitude)
    )

    heights, widths = zip(*(_hilbert_image_shape(s) for s in skeletons))
    ax.set_xlim(-0.5, max(widths) - 0.5)
    ax.set_ylim(max(heights) - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

    slider_ax = fig.add_axes([0.14, 0.07, 0.50, 0.035])
    frame_slider = Slider(
        slider_ax,
        "Frame",
        0,
        max(1, n_frames - 1),
        valinit=0,
        valstep=1,
        valfmt="%d",
    )
    if n_frames == 1:
        frame_slider.set_active(False)

    checkbox_ax = fig.add_axes([0.66, 0.012, 0.19, 0.145])
    display_options = CheckButtons(
        checkbox_ax,
        ["Radial", "Angle", "Source image"],
        [
            initial_measurement == "radial",
            initial_component == "angle",
            show_source_image,
        ],
    )

    button_ax = fig.add_axes([0.86, 0.055, 0.10, 0.055])
    play_button = Button(button_ax, "Play")
    if n_frames == 1:
        play_button.set_active(False)

    def current_mode():
        statuses = display_options.get_status()
        measurement = "radial" if statuses[0] else "intensity"
        component = "angle" if statuses[1] else "amplitude"
        return _hilbert_mode(measurement, component)

    source_clim_cache = {}

    def update_background(frame):
        source_requested = display_options.get_status()[2]
        source_image = getattr(skeletons[frame], "source_image", None)
        source_visible = source_requested and source_image is not None
        background.set_visible(source_visible)

        if not source_visible:
            return source_requested, source_image

        source_image = np.asarray(source_image)
        if source_image.ndim not in (2, 3):
            raise ValueError(
                f"source_image at frame {frame} must be a 2D grayscale "
                "or 3D color image"
            )

        background.set_data(source_image)
        height, width = source_image.shape[:2]
        background.set_extent((-0.5, width - 0.5, height - 0.5, -0.5))

        if source_image.ndim == 2:
            if source_limits is not None:
                clim = source_limits
            elif frame in source_clim_cache:
                clim = source_clim_cache[frame]
            else:
                finite = source_image[np.isfinite(source_image)]
                if finite.size == 0:
                    clim = (0, 1)
                else:
                    vmin = float(np.min(finite))
                    vmax = float(np.max(finite))
                    if vmin == vmax:
                        margin = 0.5 if vmin == 0 else abs(vmin) * 0.01
                        vmin -= margin
                        vmax += margin
                    clim = (vmin, vmax)
                source_clim_cache[frame] = clim
            background.set_clim(*clim)

        return source_requested, source_image

    def update(_=None):
        frame = int(np.clip(frame_slider.val, 0, n_frames - 1))
        mode = current_mode()
        data = frame_data(frame)
        source_requested, source_image = update_background(frame)

        segment_values = display_values[mode][
            data["segment_elements"], frame
        ]
        point_values = display_values[mode][data["point_elements"], frame]

        tube_lines.set_segments(data["segments"])
        tube_lines.set_array(np.ma.masked_invalid(segment_values))
        tube_lines.set_cmap(cmaps[mode])
        tube_lines.set_norm(norms[mode])

        isolated_points.set_offsets(data["points"])
        isolated_points.set_array(np.ma.masked_invalid(point_values))
        isolated_points.set_cmap(cmaps[mode])
        isolated_points.set_norm(norms[mode])

        colorbar.update_normal(scale_mappables[mode])
        colorbar.set_label(
            _hilbert_mode_label(mode, normalize_amplitude)
        )
        title = (
            f"Frame {frame} / {n_frames - 1} — Tube-element "
            f"{_hilbert_mode_label(mode, normalize_amplitude)}"
        )
        if source_requested and source_image is None:
            title += " — no source image"
        ax.set_title(title)
        fig.canvas.draw_idle()

    interval = max(1, round(1000 / frames_per_second))
    timer = fig.canvas.new_timer(interval=interval)
    playing = False

    def stop_playback():
        nonlocal playing
        playing = False
        timer.stop()
        play_button.label.set_text("Play")
        fig.canvas.draw_idle()

    def advance_frame():
        frame = int(frame_slider.val)
        if frame >= n_frames - 1:
            if loop:
                frame_slider.set_val(0)
            else:
                stop_playback()
            return

        next_frame = frame + 1
        frame_slider.set_val(next_frame)
        if next_frame == n_frames - 1 and not loop:
            stop_playback()

    timer.add_callback(advance_frame)

    def toggle_playback(_event):
        nonlocal playing
        if n_frames == 1:
            return
        if playing:
            stop_playback()
            return
        if int(frame_slider.val) >= n_frames - 1:
            frame_slider.set_val(0)

        playing = True
        play_button.label.set_text("Pause")
        timer.start()
        fig.canvas.draw_idle()

    def close_viewer(_event):
        timer.stop()

    frame_slider.on_changed(update)
    display_options.on_clicked(update)
    play_button.on_clicked(toggle_playback)
    fig.canvas.mpl_connect("close_event", close_viewer)

    fig._skelseq_tube_hilbert_controls = (
        frame_slider,
        display_options,
        play_button,
        timer,
        frame_cache,
    )
    fig._skelseq_tube_hilbert_data = {
        "tube_elements": tube_elements,
        "tube_lengths": tube_lengths,
        "all_element_points": all_element_points,
        "traces": trace_positions,
        "raw_values": raw_values,
        "display_values": display_values,
        "statistics": statistics,
        "limits": limits,
    }

    update()
    if autoplay and n_frames > 1:
        toggle_playback(None)
    plt.show()
    return fig, ax, frame_slider, display_options, play_button
# =============================================================================
# Skeleton path-subdivision utility
# =============================================================================

def subdivide_skeleton(skeleton, target_length):
    """Return a path-subdivided copy of a Skan ``Skeleton``.

    For each original path of length ``D``, the number of new paths is the
    nearest positive integer to ``D / target_length``.  Boundaries are placed
    at equal fractions of ``D`` and snapped to the nearest existing skeleton
    nodes.  Adjacent new paths share their boundary node.

    The returned object has the same Python class as ``skeleton``.  Its graph,
    coordinates, degrees, images, and other graph-level data are shared with
    the original object, while its path matrix, number of paths, and distances
    are replaced.

    Parameters
    ----------
    skeleton
        A ``skan.csr.Skeleton`` object.
    target_length
        Desired path length in the units implied by ``skeleton.spacing``.

    Returns
    -------
    skan.csr.Skeleton
        A shallow copy of ``skeleton`` with a balanced path decomposition.

    Notes
    -----
    ``prune_paths`` and any operation that reconstructs paths from
    ``skeleton_image`` remain unsafe: Skan will not preserve artificial
    degree-2 path endpoints during reconstruction.

    This function is intended for use immediately after ordinary
    skeletonization, before adding any custom path-indexed data.
    """

    _validate_input(skeleton, target_length)
    target_length = float(target_length)

    new_node_paths = []
    new_data_paths = []
    new_lengths = []

    for original_path in range(skeleton.n_paths):
        nodes, values = _path_with_data(skeleton, original_path)
        cumulative = _cumulative_lengths(skeleton, nodes)
        cut_indices = _balanced_cut_indices(cumulative, target_length)
        boundaries = np.concatenate(([0], cut_indices, [len(nodes) - 1]))

        for start, end in zip(boundaries[:-1], boundaries[1:]):
            start = int(start)
            end = int(end)

            new_node_paths.append(nodes[start : end + 1].copy())
            new_data_paths.append(values[start : end + 1].copy())
            new_lengths.append(float(cumulative[end] - cumulative[start]))

    subdivided = copy.copy(skeleton)
    subdivided.paths = _make_path_matrix(
        node_paths=new_node_paths,
        data_paths=new_data_paths,
        number_of_nodes=skeleton.graph.shape[0],
    )
    subdivided.n_paths = len(new_node_paths)

    # Skan caches path distances.  Replace both the cache and its validity flag
    # so path_lengths() immediately returns the lengths of the new paths.
    subdivided.distances = np.asarray(new_lengths, dtype=float)
    subdivided._distances_initialized = True

    return subdivided


def _validate_input(skeleton, target_length):
    """Validate the minimum Skeleton interface and target subdivision length.

    Parameters
    ----------
    skeleton
        Candidate Skan-like Skeleton object.
    target_length
        Requested positive, finite element length.

    Returns
    -------
    None
        Raises ``TypeError`` or ``ValueError`` when validation fails.
    """
    required = (
        "graph",
        "coordinates",
        "spacing",
        "n_paths",
        "path",
        "path_with_data",
    )
    missing = [name for name in required if not hasattr(skeleton, name)]
    if missing:
        raise TypeError(
            "skeleton is missing required Skeleton attributes: "
            + ", ".join(missing)
        )

    if not np.isfinite(target_length) or target_length <= 0:
        raise ValueError("target_length must be a positive finite number")


def _path_with_data(skeleton, path_index):
    """Read one ordered path and its native sparse-matrix values.

    Parameters
    ----------
    skeleton
        Skan-like Skeleton providing ``path`` and ``path_with_data``.
    path_index
        Index of the path to read.

    Returns
    -------
    nodes : numpy.ndarray
        Ordered one-dimensional node-index array.
    values : numpy.ndarray
        Path-matrix values corresponding one-to-one with ``nodes``.
    """

    nodes = np.asarray(skeleton.path(path_index), dtype=np.int64)
    if nodes.ndim != 1 or len(nodes) == 0:
        raise ValueError("every original path must contain at least one node")

    data_nodes, values = skeleton.path_with_data(path_index)
    data_nodes = np.asarray(data_nodes)
    values = np.asarray(values)

    if not np.array_equal(data_nodes, nodes) or len(values) != len(nodes):
        raise ValueError("path() and path_with_data() returned different nodes")

    return nodes, values


def _cumulative_lengths(skeleton, nodes):
    """Calculate cumulative physical arc length along an ordered node path.

    Parameters
    ----------
    skeleton
        Skeleton providing node ``coordinates`` and per-axis ``spacing``.
    nodes
        Ordered one-dimensional node-index sequence.

    Returns
    -------
    numpy.ndarray
        Cumulative length at every node, beginning with zero.
    """

    if len(nodes) == 1:
        return np.zeros(1, dtype=float)

    coordinates = np.asarray(skeleton.coordinates[nodes], dtype=float)
    spacing = np.asarray(skeleton.spacing, dtype=float)
    step_vectors = np.diff(coordinates, axis=0) * spacing
    step_lengths = np.linalg.norm(step_vectors, axis=1)
    return np.concatenate(([0.0], np.cumsum(step_lengths)))


def _balanced_cut_indices(
    cumulative_lengths,
    target_length,
):
    """Choose node indices nearest to balanced arc-length boundaries.

    Parameters
    ----------
    cumulative_lengths
        Increasing cumulative distances for all nodes of one path.
    target_length
        Desired physical length of each subdivided path.

    Returns
    -------
    numpy.ndarray
        Strictly increasing internal cut indices. Path endpoints are excluded.
    """

    cumulative = np.asarray(cumulative_lengths, dtype=float)
    number_of_edges = len(cumulative) - 1
    total_length = float(cumulative[-1])

    if number_of_edges <= 0 or total_length == 0:
        return np.empty(0, dtype=int)

    number_of_parts = int(np.floor(total_length / target_length + 0.5))
    number_of_parts = min(max(1, number_of_parts), number_of_edges)

    if number_of_parts == 1:
        return np.empty(0, dtype=int)

    target_boundaries = (
        np.arange(1, number_of_parts, dtype=float)
        * total_length
        / number_of_parts
    )

    cuts = []
    previous = 0
    final_node = len(cumulative) - 1

    for boundary_number, target in enumerate(target_boundaries, start=1):
        minimum = previous + 1
        edges_still_needed = number_of_parts - boundary_number
        maximum = final_node - edges_still_needed

        right = int(np.searchsorted(cumulative, target, side="left"))
        left = right - 1
        candidates = {
            int(np.clip(left, minimum, maximum)),
            int(np.clip(right, minimum, maximum)),
        }
        cut = min(
            candidates,
            key=lambda index: (abs(cumulative[index] - target), index),
        )

        cuts.append(cut)
        previous = cut

    return np.asarray(cuts, dtype=int)


def _make_path_matrix(
    node_paths,
    data_paths,
    number_of_nodes,
):
    """Build Skan's ordered CSR path representation without sorting rows.

    Parameters
    ----------
    node_paths
        Sequence of ordered node-index arrays, one per subdivided path.
    data_paths
        Sequence of path-value arrays aligned with ``node_paths``.
    number_of_nodes
        Column count for the resulting sparse matrix.

    Returns
    -------
    scipy.sparse.csr_matrix
        CSR matrix whose rows retain the supplied node order.
    """

    row_lengths = np.fromiter(
        (len(path) for path in node_paths),
        dtype=np.int64,
        count=len(node_paths),
    )
    indptr = np.concatenate(([0], np.cumsum(row_lengths)))

    if node_paths:
        indices = np.concatenate(node_paths).astype(np.int64, copy=False)
        data = np.concatenate(data_paths)
    else:
        indices = np.empty(0, dtype=np.int64)
        data = np.empty(0, dtype=float)

    return csr_matrix(
        (data, indices, indptr),
        shape=(len(node_paths), number_of_nodes),
    )


# =============================================================================
# Tube element mass regions and tracked mass graphs
# =============================================================================

def _tube_mass_point_key(point):
    """Normalize (path, index), including NumPy values; None means invalid."""
    if point is None:
        return None
    try:
        if len(point) != 2:
            return None
        key = tuple(int(value) for value in point)
        if any(value != integer for value, integer in zip(point, key)):
            return None
        return key if min(key) >= 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _tube_mass_frame_splits(skeleton):
    if not hasattr(skeleton, "splits"):
        raise AttributeError("Skeleton.splits is missing; generate tube elements first.")
    # Trackers can coalesce onto the same split, so draw/count that key once.
    return sorted({key for point in skeleton.splits
                   if (key := _tube_mass_point_key(point)) is not None})


def _tube_mass_map(skeleton):
    if not hasattr(skeleton, "mass_map_tube"):
        raise AttributeError(
            "Skeleton.mass_map_tube is missing; run aggregate_tube_masses() first."
        )
    return skeleton.mass_map_tube


def _tube_mass_frame_labels(skeleton, colors, mask_foreground):
    """0=background, 1/2=elements, 3=unassigned, 4=overlap."""
    foreground = np.asarray(skeleton.mask) == mask_foreground
    if foreground.ndim != 2:
        raise ValueError("Skeleton.mask must be a 2D array.")
    labels = np.zeros(foreground.shape, dtype=np.uint8)
    labels[foreground] = 3
    mass_map = _tube_mass_map(skeleton)
    splits = _tube_mass_frame_splits(skeleton)
    previous_path = None
    rank = 0
    for split in splits:
        if split[0] != previous_path:
            rank = 0
            previous_path = split[0]
        color_number = 1 + rank % 2
        rank += 1
        if split not in mass_map:
            raise KeyError(f"mass_map_tube has no entry for split {split}.")
        coordinates = np.asarray(mass_map[split])
        if coordinates.size == 0:
            continue
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError(f"Mask coordinates for {split} must have shape (N, 2).")
        indices = coordinates.astype(np.intp, copy=False)
        if not np.array_equal(coordinates, indices):
            raise ValueError(f"Mask coordinates for {split} must be integers.")
        rows, columns = indices.T
        height, width = labels.shape
        if (np.any(rows < 0) or np.any(rows >= height)
                or np.any(columns < 0) or np.any(columns >= width)):
            raise ValueError(f"Mask coordinates for {split} are outside the image.")
        if not np.all(foreground[rows, columns]):
            raise ValueError(
                f"Some coordinates for {split} are outside the foreground mask. "
                "Check mask_foreground (0 for the supplied notebook)."
            )
        old_labels = labels[rows, columns]
        overlap = (old_labels == 1) | (old_labels == 2) | (old_labels == 4)
        labels[rows, columns] = color_number
        labels[rows[overlap], columns[overlap]] = 4
    counts = {
        "pixels": int(np.count_nonzero(foreground)),
        "elements": len(splits),
        "unassigned": int(np.count_nonzero(labels == 3)),
        "overlap": int(np.count_nonzero(labels == 4)),
    }
    return labels, counts


def _tube_mass_skeleton_geometry(skeleton, colors):
    """Return centerline geometry using the region viewer's split ordering."""
    segments, segment_colors = [], []
    single_points, point_colors = [], []
    previous_path = None
    rank = 0
    start = 0
    for split in _tube_mass_frame_splits(skeleton):
        path, end = split
        if path != previous_path:
            coordinates = np.asarray(skeleton.path_coordinates(path), dtype=float)
            if coordinates.ndim != 2 or coordinates.shape[1] != 2:
                raise ValueError("Skeleton path coordinates must have shape (N, 2).")
            previous_path = path
            rank = 0
            start = 0
        if end >= len(coordinates):
            raise ValueError(f"Split {split} lies beyond the end of its skeleton path.")
        # Include the preceding split vertex to draw the connecting edge,
        # keeping the centerline continuous between adjacent elements.
        points = coordinates[start:end + 1, ::-1]
        color = colors[rank % 2]
        if len(points) > 1:
            segments.append(points)
            segment_colors.append(color)
        elif len(points) == 1:
            single_points.append(points[0])
            point_colors.append(color)
        start = end
        rank += 1
    return segments, segment_colors, single_points, point_colors


def visualize_skelseq_mass_regions(
    skelseq, colors=("#0072B2", "#E69F00"), start_frame=0,
    show_image=False, mask_foreground=0, frame_numbers=None, figsize=(8, 7),
    show_skeleton=False, skeleton_colors=("#D500F9", "#00E676"),
    skeleton_width=2.0,
):
    """Show tube-owned mask regions with a frame slider and overlay checkboxes.

    Adjacent elements along each path alternate the two supplied colors.
    Unassigned foreground is gray; pixels owned by multiple elements are pink.
    The title reports both counts. Background is white, or the source image
    when the Image checkbox is enabled. Pixel coordinates are (row, column).

    The Skeleton checkbox overlays tube element centerlines, alternating
    magenta/green by default in the same order as the mask regions. A white
    outline makes the lines visible on the mask. Set show_skeleton=True to
    enable it initially; skeleton_colors supplies two alternative colors and
    skeleton_width controls the line width in points. The overlay updates on
    frame changes and retains its checkbox state.

    Toolbar pan/zoom works and the chosen viewport persists on frame changes.
    Scroll-wheel zoom is disabled. Frame indices are 0..len(seq)-1; optional
    frame_numbers changes the displayed frame labels, not slider indexing.

    Return (fig, ax, slider, image_checkbox); the last widget now contains both
    Image and Skeleton checkboxes. For a single frame slider is None.
    Keep the returned tuple assigned so the widgets stay alive.
    """
    n_frames = len(skelseq.seq)
    if n_frames == 0:
        raise ValueError("SkelSeq.seq is empty.")
    if len(colors) != 2:
        raise ValueError("Supply exactly two colors.")
    if len(skeleton_colors) != 2:
        raise ValueError("Supply exactly two skeleton colors.")
    skeleton_colors = [to_rgba(color) for color in skeleton_colors]
    if not np.isfinite(skeleton_width) or skeleton_width <= 0:
        raise ValueError("skeleton_width must be a positive finite number.")
    if (not isinstance(start_frame, (int, np.integer))
            or not 0 <= start_frame < n_frames):
        raise ValueError("start_frame must be a valid integer frame index.")
    if frame_numbers is None:
        frame_numbers = np.arange(n_frames)
    elif len(frame_numbers) != n_frames:
        raise ValueError("frame_numbers must contain one value per skeleton.")

    cmap = ListedColormap([
        (0, 0, 0, 0), to_rgba(colors[0]), to_rgba(colors[1]),
        to_rgba("#B0B0B0"), to_rgba("#CC79A7"),
    ])
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(bottom=0.18, top=0.89)
    ax.set_facecolor("white")
    ax.set_xlabel("Column (x)")
    ax.set_ylabel("Row (y)")
    ax.set_aspect("equal")

    initial_labels, initial_counts = _tube_mass_frame_labels(
        skelseq.seq[start_frame], colors, mask_foreground
    )
    height, width = initial_labels.shape
    extent = (-0.5, width - 0.5, height - 0.5, -0.5)
    image_artist = ax.imshow(
        np.zeros((1, 1)), cmap="gray", origin="upper", extent=extent,
        interpolation="nearest", visible=False, zorder=0,
    )
    region_artist = ax.imshow(
        initial_labels, cmap=cmap, vmin=0, vmax=4, origin="upper",
        interpolation="nearest", extent=extent, zorder=1,
    )
    skeleton_outline = LineCollection(
        [], colors="white", linewidths=skeleton_width + 1.5,
        capstyle="round", visible=False, zorder=2,
    )
    skeleton_artist = LineCollection(
        [], linewidths=skeleton_width, capstyle="round", visible=False, zorder=3,
    )
    ax.add_collection(skeleton_outline, autolim=False)
    ax.add_collection(skeleton_artist, autolim=False)
    skeleton_points = ax.scatter(
        [], [], s=4 * skeleton_width ** 2, edgecolors="white", linewidths=0.7,
        visible=False, zorder=4,
    )
    checkbox_ax = fig.add_axes([0.78, 0.022, 0.17, 0.105])
    image_checkbox = CheckButtons(
        checkbox_ax, ["Image", "Skeleton"], [bool(show_image), bool(show_skeleton)]
    )
    slider = None
    if n_frames > 1:
        slider_ax = fig.add_axes([0.15, 0.055, 0.56, 0.025])
        slider = Slider(
            slider_ax, "Frame", 0, n_frames - 1,
            valinit=start_frame, valstep=1, valfmt="%0.0f",
        )

    region_legend = [
        Patch(facecolor=colors[0], label="Alternating A"),
        Patch(facecolor=colors[1], label="Alternating B"),
        Patch(facecolor="#B0B0B0", label="Unassigned"),
        Patch(facecolor="#CC79A7", label="Overlap"),
    ]
    state = {"frame": int(start_frame), "counts": initial_counts, "skeleton_frame": None}

    def update_legend():
        handles = list(region_legend)
        if image_checkbox.get_status()[1]:
            handles.extend([
                Line2D([], [], color=skeleton_colors[0], linewidth=skeleton_width,
                       label="Skeleton A"),
                Line2D([], [], color=skeleton_colors[1], linewidth=skeleton_width,
                       label="Skeleton B"),
            ])
        ax.legend(handles=handles, loc="upper right", fontsize=8)

    def update_title():
        counts = state["counts"]
        ax.set_title(
            f"Frame {frame_numbers[state['frame']]} | "
            f"{counts['elements']} elements | {counts['pixels']:,} mask pixels\n"
            f"Unassigned: {counts['unassigned']:,} | "
            f"Overlap: {counts['overlap']:,}", fontsize=10,
        )

    def update_image():
        source = getattr(skelseq.seq[state["frame"]], "source_image", None)
        visible = bool(image_checkbox.get_status()[0]) and source is not None
        image_artist.set_visible(visible)
        if visible:
            source = np.asarray(source)
            if source.shape[:2] != region_artist.get_array().shape:
                raise ValueError("source_image and mask must have the same image shape.")
            image_artist.set_data(source)
            if source.ndim == 2:
                image_artist.set_clim(float(np.nanmin(source)), float(np.nanmax(source)))
        region_artist.set_alpha(0.8 if visible else 1.0)

    def update_skeleton():
        visible = bool(image_checkbox.get_status()[1])
        for artist in (skeleton_outline, skeleton_artist, skeleton_points):
            artist.set_visible(visible)
        # Build geometry only when the overlay is enabled, caching one frame.
        if visible and state["skeleton_frame"] != state["frame"]:
            segments, line_colors, points, point_colors = _tube_mass_skeleton_geometry(
                skelseq.seq[state["frame"]], skeleton_colors
            )
            skeleton_outline.set_segments(segments)
            skeleton_artist.set_segments(segments)
            skeleton_artist.set_colors(line_colors)
            skeleton_points.set_offsets(np.asarray(points, dtype=float).reshape(-1, 2))
            skeleton_points.set_facecolors(point_colors)
            state["skeleton_frame"] = state["frame"]

    def set_frame(value):
        frame = int(value)
        if frame == state["frame"]:
            return
        labels, counts = _tube_mass_frame_labels(skelseq.seq[frame], colors, mask_foreground)
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        height, width = labels.shape
        new_extent = (-0.5, width - 0.5, height - 0.5, -0.5)
        region_artist.set_data(labels)
        region_artist.set_extent(new_extent)
        image_artist.set_extent(new_extent)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        state.update(frame=frame, counts=counts)
        update_image()
        update_skeleton()
        update_title()
        fig.canvas.draw_idle()

    def toggle_overlay(label):
        update_image()
        update_skeleton()
        if label == "Skeleton":
            update_legend()
        fig.canvas.draw_idle()

    if slider is not None:
        slider.on_changed(set_frame)
    image_checkbox.on_clicked(toggle_overlay)
    # Remove scroll callbacks without removing toolbar pan/zoom callbacks.
    for callback_id in list(fig.canvas.callbacks.callbacks.get("scroll_event", {})):
        fig.canvas.mpl_disconnect(callback_id)
    update_image()
    update_skeleton()
    update_legend()
    update_title()
    # Retain widgets and callbacks even if the caller only keeps the figure.
    fig._tube_mass_widgets = (slider, image_checkbox, set_frame, toggle_overlay)
    plt.show()
    return fig, ax, slider, image_checkbox


def _tube_mass_tracked_split(skelseq, point, frame):
    """Read the notebook's dict/list tracks, or a callable track."""
    if not hasattr(skelseq, "split_tracker"):
        raise AttributeError("SkelSeq.split_tracker is missing; generate tube elements first.")
    if point not in skelseq.split_tracker:
        raise KeyError(f"split_tracker has no track for initial split {point}.")
    tracker = skelseq.split_tracker[point]
    try:
        tracked = tracker(frame) if callable(tracker) else tracker[frame]
    except (KeyError, IndexError):
        return None
    return _tube_mass_point_key(tracked)


def plot_skelseq_mass(
    skelseq, paths=None, tube_groups=None, labels=None, frame_numbers=None,
    missing="nan", figsize=(9, 4), ax=None,
):
    """Plot summed mask-pixel counts for tracked paths or groups of elements.

    Supply exactly one of:
      paths=[0, 2, ...]: one line per initial path, tracking all its elements.
      tube_groups=[[(path, index), ...], ...]: one line per group of initial splits.

    Path IDs and split points always refer to seq[0]. Both dictionary/list
    split_tracker[point][frame] and callable split_tracker[point](frame) work.
    Mass is the sum of len(mass_map_tube[current_split]) over each group's
    distinct current splits. Duplicate inputs or coalesced tracks count once
    within a line; separate lines are allowed to contain the same elements.

    missing='nan' (default): a gap when any element cannot be tracked or its
    current split is absent from mass_map_tube. missing='zero': such elements
    contribute zero and the remaining elements are summed. Empty mass arrays
    always contribute zero. Short tracks and (-1, -1), -1, or None are supported.

    labels: optional names for lines. frame_numbers: optional x coordinates,
    one per skeleton (e.g. np.arange(start_index, end_index)). Defaults to 0..N-1.
    Return (fig, ax, masses), where masses[label] is a length-N float array.
    """
    n_frames = len(skelseq.seq)
    if n_frames == 0:
        raise ValueError("SkelSeq.seq is empty.")
    if (paths is None) == (tube_groups is None):
        raise ValueError("Supply exactly one of paths or tube_groups.")
    if missing not in ("nan", "zero"):
        raise ValueError("missing must be 'nan' or 'zero'.")
    initial_splits = _tube_mass_frame_splits(skelseq.seq[0])
    initial_set = set(initial_splits)

    if paths is not None:
        paths = list(paths)
        if not paths or any(not isinstance(p, (int, np.integer)) or p < 0 for p in paths):
            raise ValueError("paths must be a nonempty list of nonnegative path integers.")
        if len(set(paths)) != len(paths):
            raise ValueError("paths contains duplicate path numbers.")
        groups = [[point for point in initial_splits if point[0] == p] for p in paths]
        for path, group in zip(paths, groups):
            if not group:
                raise ValueError(f"Initial path {path} has no tube elements in splits.")
        default_labels = [f"Path {p}" for p in paths]
    else:
        groups = []
        for number, points in enumerate(tube_groups):
            group = []
            seen = set()
            for point in points:
                key = _tube_mass_point_key(point)
                if key is None or key not in initial_set:
                    raise ValueError(f"{point!r} in group {number} is not an initial split.")
                if key not in seen:
                    group.append(key)
                    seen.add(key)
            if not group:
                raise ValueError(f"Tube group {number} is empty.")
            groups.append(group)
        if not groups:
            raise ValueError("tube_groups must contain at least one group.")
        default_labels = [f"Group {number + 1}" for number in range(len(groups))]

    labels = default_labels if labels is None else [str(label) for label in labels]
    if len(labels) != len(groups) or len(set(labels)) != len(labels):
        raise ValueError("labels must provide one unique name per line.")
    frames = np.arange(n_frames) if frame_numbers is None else np.asarray(frame_numbers)
    if frames.ndim != 1 or len(frames) != n_frames:
        raise ValueError("frame_numbers must be a 1D sequence with one value per skeleton.")
    masses = {label: np.zeros(n_frames, dtype=float) for label in labels}
    for frame, skeleton in enumerate(skelseq.seq):
        mass_map = _tube_mass_map(skeleton)
        for label, group in zip(labels, groups):
            current_splits = set()
            incomplete = False
            for initial_point in group:
                current = _tube_mass_tracked_split(skelseq, initial_point, frame)
                if current is None or current not in mass_map:
                    incomplete = True
                else:
                    current_splits.add(current)
            masses[label][frame] = (
                np.nan if incomplete and missing == "nan"
                else sum(len(mass_map[point]) for point in current_splits)
            )

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    for label, values in masses.items():
        ax.plot(frames, values, label=label)
    ax.set_xlabel("Frame")
    ax.set_ylabel("Mass (mask pixel count)")
    ax.set_title("Tracked tube element mass")
    ax.grid(True, alpha=0.25)
    ax.legend()
    if len(frames) > 1:
        ax.margins(x=0)
    else:
        for line in ax.lines[-len(masses):]:
            line.set_marker("o")
    fig.tight_layout()
    plt.show()
    return fig, ax, masses
