"""Chart styles shared by the manuscript and its presentation."""

PROFILE_STYLE = {
    'font.family': 'DejaVu Sans', 'font.size': 9.5, 'pdf.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
    'axes.edgecolor': '#b9c6c6', 'axes.labelcolor': '#335661', 'axes.titlecolor': '#173e49',
    'text.color': '#173e49', 'xtick.color': '#48636c', 'ytick.color': '#48636c',
    'legend.frameon': False, 'lines.linewidth': 1.55,
}
PROFILE_COLORS = dict(tou='#ad5819', mfg='#167565', vpp='#75436e',
                      bess='#366882', baseline='#788185')
OWNERSHIP_COLORS = ('#dea83a', '#cd812e', '#ae572d', '#854034', '#4e2638')
ATTACHMENT_COLORS = ('#7c8887', '#cfaa4b', '#ca8137', '#ad542e', '#8b4970', '#406d8c', '#167565')
PV_BAND_COLORS = ('#d5a034', '#be7426', '#a64a2d', '#719b88', '#49927d',
                  '#267869', '#195449', '#a4779b', '#805774', '#573d56')
INK = '#173e49'


def style_profile(ax, zero=True):
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e1e7e6', lw=.75)
    ax.tick_params(length=0, pad=5)
    if zero:
        ax.axhline(0, color='#9ba9a9', lw=.75, zorder=1)
