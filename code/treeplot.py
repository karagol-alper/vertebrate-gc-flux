
"""Phylogram drawing for a dirflux.Tree (root at left, tips at right)."""
import numpy as np

def tip_order(tree):
    order = []
    def rec(v):
        if tree.is_tip[v]:
            order.append(v); return
        for c in tree.children[v]:
            rec(c)
    rec(tree.root)
    return order

def layout(tree, use_lengths=True):
    x = np.zeros(tree.n); y = np.zeros(tree.n)
    for v in tree.preorder:
        if v != tree.root:
            x[v] = x[tree.parent[v]] + (tree.blen[v] if use_lengths else 1.0)
    order = tip_order(tree)
    for k, v in enumerate(order):
        y[v] = k
    for v in tree.postorder:
        if not tree.is_tip[v]:
            y[v] = np.mean([y[c] for c in tree.children[v]])
    return x, y, order

def draw(ax, tree, branch_color, lw=1.2, labels=None, label_color=None, fontsize=7, use_lengths=True):
    x, y, order = layout(tree, use_lengths)
    for v in range(tree.n):
        if v == tree.root: continue
        p = tree.parent[v]
        c = branch_color(v)
        ax.plot([x[p], x[v]], [y[v], y[v]], color=c, lw=lw, solid_capstyle="butt")
    for v in range(tree.n):
        if tree.is_tip[v] or not tree.children[v]: continue
        ys = [y[c] for c in tree.children[v]]
        ax.plot([x[v], x[v]], [min(ys), max(ys)], color="0.35", lw=lw * 0.8)
    if labels is not None:
        for v in order:
            ax.text(x[v] + 0.01 * x.max(), y[v], labels.get(tree.name[v], tree.name[v]), va="center", ha="left",
                    fontsize=fontsize, color=(label_color(v) if label_color else "0.1"), style="italic")
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.axis("off")
    return x, y, order
