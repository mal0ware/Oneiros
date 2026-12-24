# Draws the Oneiros README figures as paired light/dark SVGs. Every letter is an outline.
#   MAL0_FONT_DIR=<fonts folder> python tools/figures.py
# Data comes from the repo's own files: docs/trajectories.json (tools/export_trajectories.py),
# docs/seed_sweep.json and web/bench_results.json. Figures that are diagrams say so in their alt text.
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from figkit import Fig, fmt, measure

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'assets')
os.makedirs(OUT, exist_ok=True)
def load(p): return json.load(open(os.path.join(ROOT, p), encoding='utf-8'))

TH = {
 'dark': dict(bg='#080C1C', surf='#0E1430', surf2='#161F44', stroke='#2B3868', ink='#E8EDFF', ink2='#B2BDE0',
              ink3='#7F8CB8', acc='#5BE0E8', violet='#A99BFF', star='#FFD36B', red='#FF7D8A', grid='#151E40', onacc='#06101E'),
 'light': dict(bg='#F3F5FC', surf='#FDFDFF', surf2='#E7EBF8', stroke='#C5CCE6', ink='#0F1733', ink2='#414C75',
               ink3='#6A7499', acc='#0A7E8C', violet='#5B47D6', star='#B77C00', red='#C23A4B', grid='#E6EAF6', onacc='#FFFFFF'),
}

def frame(f, th, h=None, r=22):
    f.rect(1, 1, f.w - 2, (h or f.h) - 2, fill=th['surf'], stroke=th['stroke'], r=r, sw=1.5)

def head(f, th, x, y, s):
    f.t(x, y, s, 'M6', 13, th['ink3'], track=0.12)

def star(f, cx, cy, r, fill):
    import math
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * 0.45
        pts.append(f'{fmt(cx + rr * math.cos(a))} {fmt(cy + rr * math.sin(a))}')
    f.path('M' + 'L'.join(pts) + 'Z', fill=fill)

def sub(f, x, y, main, small, size, col):
    f.t(x, y, main, 'G6', size, col)
    w = measure(main, 'G6', size)
    f.t(x + w + 1, y + size * 0.2, small, 'G4', size * 0.62, col)
    return w + measure(small, 'G4', size * 0.62) + 1

def panel(f, th, x, y, s, data, kind, label, sublabel):
    box = data['box']
    def P(p): return x + p[0] / box * s, y + s - p[1] / box * s
    f.rect(x, y, s, s, fill=th['bg'], stroke=th['stroke'], r=10, sw=1.5)
    for k in (0.25, 0.5, 0.75):
        f.path(f'M{fmt(x + k * s)} {fmt(y)}V{fmt(y + s)}M{fmt(x)} {fmt(y + k * s)}H{fmt(x + s)}', stroke=th['grid'], sw=1.2, cap='butt')
    gx, gy = P(data['goal'])
    f.circle(gx, gy, data['tol'] / box * s, stroke=th['star'], sw=1.4, dash='3 4', op=0.9)
    path = data[kind]['path']
    pts = [P(p) for p in path]
    col = th['acc'] if kind == 'mpc' else th['ink3']
    d = 'M' + 'L'.join(f'{fmt(a)} {fmt(b)}' for a, b in pts)
    f.path(d, stroke=col, sw=2.6 if kind == 'mpc' else 1.6, op=1 if kind == 'mpc' else 0.8)
    for a, b in pts[1:-1:1 if kind == 'mpc' else 3]:
        f.circle(a, b, 2.2 if kind == 'mpc' else 1.5, fill=col, op=0.9)
    sx, sy = pts[0]
    f.circle(sx, sy, 6, fill=th['surf'], stroke=col, sw=2.4)
    ex, ey = pts[-1]
    f.circle(ex, ey, 6, fill=col)
    star(f, gx, gy, 11, th['star'])
    f.t(x, y + s + 30, label, 'G6', 19, th['ink'])
    f.t(x, y + s + 52, sublabel, 'M4', 13.5, th['ink3'])

# ------------------------------------------------------------------ hero
def hero(tid):
    th = TH[tid]
    tr = load('docs/trajectories.json')['0']
    n_m = len(tr['mpc']['path']) - 1; n_r = len(tr['random']['path']) - 1
    f = Fig(1280, 456, th, 'Oneiros',
            'Oneiros, a small JEPA world model that plans in latent space and is exposed to agents as MCP tools. On the right, two real episodes '
            'from the committed model on seed 0, drawn from docs/trajectories.json. In the first, the latent planner takes the dot from its start '
            'to the goal star in %d steps. In the second, random actions wander for %d steps and never reach the goal.' % (n_m, n_r))
    frame(f, th, 456)
    f.t(72, 92, 'WORLD MODEL  ·  LATENT SPACE  ·  MCP', 'M6', 15, th['acc'], track=0.14)
    f.t(68, 214, 'Oneiros', 'D8', 128, th['ink'], track=-0.02)
    f.lines(72, 266, 'A small JEPA world model that plans in latent space, exposed to agents as MCP tools.', 'G4', 27, th['ink'], 500, 36)
    f.lines(72, 384, 'It predicts the next state in its own compressed form and never draws pixels.', 'G4', 16, th['ink3'], 520, 22)
    s = 268
    panel(f, th, 640, 52, s, tr, 'mpc', 'Latent MPC', 'reached in %d steps' % n_m)
    panel(f, th, 960, 52, s, tr, 'random', 'Random actions', 'not reached in %d steps' % n_r)
    f.t(640, 434, 'Real episodes, committed checkpoint, seed 0 (docs/trajectories.json).', 'M4', 12.5, th['ink3'])
    return f.svg()

# ------------------------------------------------------------------ meters
def meters(tid):
    th = TH[tid]
    f = Fig(1280, 190, th, 'Oneiros at a glance',
            '95 percent of 20 seeded runs reach the goal with the planner against 20 percent for random actions, in a toy 2D world. '
            'The pixel model reaches the goal in 20 of 20 runs. Other training seeds of the same recipe reach 36 to 96 of 100, against 99 for the committed model. '
            'Training takes about 20 seconds on a CPU. The MCP server has 7 tools.')
    frame(f, th)
    cells = [('PLANNER', '95%', '20 seeded runs. Random actions: 20%', th['acc']),
             ('PIXEL MODEL', '20/20', 'runs. Median 9 steps, random 27.5', th['violet']),
             ('OTHER SEEDS', '36 to 96', 'of 100 pairs. The committed model: 99', th['red']),
             ('TRAINING', '~20 s', '4000 steps on a CPU, no GPU', th['star']),
             ('MCP TOOLS', '7', 'stdio server over the same planner', th['acc'])]
    cw = 1280 / 5
    for i, (a, b, c, col) in enumerate(cells):
        x = i * cw + 36
        if i: f.path(f'M{fmt(i * cw)} 30V160', stroke=th['stroke'], sw=1.2)
        f.t(x, 56, a, 'M6', 13, col, track=0.14)
        f.t(x - 3, 118, b, 'D8', 56, th['ink'], track=-0.02)
        f.lines(x, 146, c, 'G4', 14.5, th['ink3'], cw - 56, 19)
    return f.svg()

# ------------------------------------------------------------------ architecture
def node(f, th, x, y, w, h, title, sub=None, col=None, fill=None):
    f.rect(x, y, w, h, fill=fill or th['surf2'], stroke=col or th['stroke'], r=12, sw=2 if col else 1.4)
    if sub:
        f.t(x + w / 2, y + h / 2 - 3, title, 'G6', 18, th['ink'], anchor='middle')
        f.lines(x + w / 2, y + h / 2 + 18, sub, 'G4', 13.5, th['ink3'], w - 20, 17, anchor='middle')
    else:
        f.t(x + w / 2, y + h / 2 + 6, title, 'G6', 18, th['ink'], anchor='middle')

def flow(tid):
    th = TH[tid]
    f = Fig(1280, 650, th, 'How Oneiros learns and plans',
            'A diagram, not a measurement. Training lane: the current observation goes through the encoder f to a latent. The predictor g takes that '
            'latent and the action and predicts the next latent. The next observation goes through a slowly updated target encoder with stop-gradient to give the target latent. '
            'A loss compares the two: mean squared error plus a variance and covariance penalty that prevents collapse. There is no decoder. '
            'Planning lane: the current and goal observations are encoded. The cross-entropy method samples action sequences and rolls them forward 12 steps through g, '
            'scores each by the imagined latent distance to the goal, and returns the first action of the best one. The planner replans every step. '
            'Bottom: the MCP server exposes the encoder, predictor and planner as seven tools.')
    frame(f, th)
    head(f, th, 40, 50, 'TRAINING')
    y1 = 76
    node(f, th, 40, y1, 130, 66, 'Observation', 'now')
    f.arrow(174, y1 + 33, 218, y1 + 33, th['ink3'])
    node(f, th, 222, y1, 150, 66, 'Encoder f', None, col=th['acc'])
    f.arrow(376, y1 + 33, 420, y1 + 33, th['ink3'])
    node(f, th, 424, y1, 120, 66, 'Latent z')
    f.arrow(548, y1 + 33, 592, y1 + 33, th['ink3'])
    node(f, th, 596, y1, 170, 66, 'Predictor g', None, col=th['violet'])
    f.arrow(770, y1 + 33, 814, y1 + 33, th['ink3'])
    node(f, th, 818, y1, 190, 66, 'Predicted next latent')
    # action input
    f.t(681, y1 + 92, 'action', 'G4', 14, th['ink2'], anchor='middle')
    f.arrow(681, y1 + 100, 681, y1 + 70, th['ink3'])
    y2 = 188
    node(f, th, 40, y2 + 10, 130, 66, 'Observation', 'next')
    f.arrow(174, y2 + 43, 218, y2 + 43, th['ink3'])
    node(f, th, 222, y2 + 10, 322, 66, 'Target encoder', 'slow moving average of f, no gradient')
    f.arrow(548, y2 + 43, 814, y2 + 43, th['ink3'])
    node(f, th, 818, y2 + 10, 190, 66, 'Target latent')
    # loss
    f.path(f'M1012 {y1 + 33}H1050V{y1 + 78}', stroke=th['ink3'], sw=2)
    f.path(f'M1012 {y2 + 43}H1050V{y1 + 78}', stroke=th['ink3'], sw=2)
    f.arrow(1050, y1 + 78, 1090, y1 + 78, th['ink3'])
    f.rect(1094, y1 + 20, 150, 116, fill=th['surf'], stroke=th['red'], r=12, sw=2)
    f.t(1169, y1 + 52, 'Loss', 'G6', 19, th['ink'], anchor='middle')
    f.lines(1169, y1 + 76, 'squared error plus a penalty on variance and covariance', 'G4', 13, th['ink3'], 130, 16.5, anchor='middle')
    f.t(40, 298, 'No decoder and no pixel loss. The penalty and the slow target are what keep the latent from collapsing to a constant.', 'G4', 15, th['ink3'])
    f.path('M40 326H1240', stroke=th['stroke'], sw=1.2, dash='3 7')
    head(f, th, 40, 360, 'PLANNING, EVERY STEP')
    y3 = 384
    node(f, th, 40, y3, 190, 92, 'Current and goal', 'observations')
    f.arrow(234, y3 + 46, 278, y3 + 46, th['ink3'])
    node(f, th, 282, y3, 160, 92, 'Encoder f', 'both to latents', col=th['acc'])
    f.arrow(446, y3 + 46, 490, y3 + 46, th['ink3'])
    node(f, th, 494, y3, 280, 92, 'Sample action sequences', 'cross-entropy method, 3 rounds of 256, each rolled 12 steps through g', col=th['violet'])
    f.arrow(778, y3 + 46, 822, y3 + 46, th['ink3'])
    node(f, th, 826, y3, 200, 92, 'Score', 'imagined end against goal latent')
    f.arrow(1030, y3 + 46, 1074, y3 + 46, th['ink3'])
    node(f, th, 1078, y3, 162, 92, 'First action', 'goes to the environment', col=th['acc'])
    f.path(f'M1159 {y3 + 96}V{y3 + 116}H135V{y3 + 96}', stroke=th['acc'], sw=1.8, dash='2 6')
    f.arrow(135, y3 + 102, 135, y3 + 96, th['acc'], head=6)
    f.t(640, y3 + 112, 'new observation, plan again', 'G4', 13.5, th['acc'], anchor='middle')
    y4 = 548
    f.rect(40, y4, 1200, 70, fill=th['surf'], stroke=th['stroke'], r=14, sw=1.4)
    f.t(60, y4 + 28, 'MCP SERVER', 'M6', 12.5, th['acc'], track=0.12)
    names = ['encode_observation', 'predict_rollout', 'plan_to_goal', 'plan_trajectory', 'model_info', 'reset_env', 'step_env']
    x = 60
    for n in names:
        w = measure(n, 'M4', 13.5) + 22
        f.rect(x, y4 + 38, w, 22, fill='none', stroke=th['stroke'], r=11, sw=1.3)
        f.t(x + w / 2, y4 + 54, n, 'M4', 13.5, th['ink2'], anchor='middle')
        x += w + 8
    return f.svg()

# ------------------------------------------------------------------ seeds
def seeds(tid):
    th = TH[tid]
    sw = load('docs/seed_sweep.json')
    rows = sw['rows']
    def by(recipe): return [r['open']['reached'] for r in rows if r['recipe'] == recipe and 'open' in r]
    committed = [r['open']['reached'] for r in rows if r['recipe'] == 'committed checkpoint.pt'][0]
    groups = [('Same recipe, 5 fresh seeds', '200 episodes, no wall', by('open-200')),
              ('More data, half with a wall', '400 episodes', by('walls-400')),
              ('Half with a wall', '200 episodes', by('walls-200'))]
    means = [round(sum(g[2]) / len(g[2])) for g in groups]
    f = Fig(1280, 500, th, 'Goals reached by training seed',
            'Strip chart of goals reached out of 100 open-box start and goal pairs. The committed checkpoint reaches %d. Five fresh seeds of its own recipe reach %s, mean %d. '
            'A recipe with 400 episodes, half with a wall, reaches %s, mean %d. A recipe with 200 episodes, half with a wall, reaches %s, mean %d. '
            'Source: docs/seed_sweep.json.' % (committed, ', '.join(map(str, groups[0][2])), means[0], ', '.join(map(str, groups[1][2])), means[1], ', '.join(map(str, groups[2][2])), means[2]))
    frame(f, th)
    head(f, th, 40, 50, 'OPEN-BOX GOALS REACHED OF 100 PAIRS, BY TRAINING SEED')
    x0, x1 = 400, 1210
    def X(v): return x0 + (x1 - x0) * v / 100
    ytop = 92
    for v in (0, 20, 40, 60, 80, 100):
        f.path(f'M{fmt(X(v))} {ytop}V404', stroke=th['grid'] if v not in (0,) else th['stroke'], sw=1.4, cap='butt')
        f.t(X(v), 428, str(v), 'M4', 13, th['ink3'], anchor='middle')
    rowsd = [('Committed model', 'checkpoint.pt, seed 0', [committed], None)] + [(a, b, c, m) for (a, b, c), m in zip(groups, means)]
    for i, (a, b, vals, m) in enumerate(rowsd):
        y = 146 + i * 82
        f.t(40, y - 2, a, 'G6', 19, th['ink'])
        f.t(40, y + 20, b, 'M4', 13.5, th['ink3'])
        if m is not None: f.t(40, y + 40, 'mean %d, marked |' % m, 'M4', 13.5, th['ink2'])
        f.path(f'M{fmt(X(0))} {y}H{fmt(X(100))}', stroke=th['stroke'], sw=1, dash='2 6', cap='butt')
        if m is not None:
            f.rect(X(min(vals)), y - 10, X(max(vals)) - X(min(vals)), 20, fill=th['violet'], r=10, op=0.14)
        prev = None
        for j, v in enumerate(sorted(vals)):
            col = th['acc'] if i == 0 else th['violet']
            f.circle(X(v), y, 10, fill=col)
            low = prev is not None and v - prev < 6
            f.t(X(v), y + (32 if low else -18), str(v), 'M6', 14, th['ink'], anchor='middle')
            prev = v
        if m is not None:
            f.path(f'M{fmt(X(m))} {y - 14}V{y + 14}', stroke=th['ink'], sw=2.4)
    f.t(40, 484, 'The 95% in the README belongs to the committed model. Its own recipe, trained fresh, reaches 36 to 96.', 'G4', 15, th['ink3'])
    return f.svg()

# ------------------------------------------------------------------ robustness
def limits(tid):
    th = TH[tid]
    b = {r['name']: r for r in load('web/bench_results.json')['rows']}
    errs = [('none', 'cem'), ('0.24', 'cem-err0.1'), ('0.46', 'cem-err0.2'), ('0.69', 'cem-err0.3'), ('1.10', 'cem-err0.5')]
    wall = [('Open box', 'cem-nowall-across', th['acc']), ('Wall, planner', 'cem-wall', th['violet']), ('Wall, random shooting', 'rs768-wall', th['violet']), ('Wall, random actions', 'random-wall', th['ink3'])]
    f = Fig(1280, 470, th, 'What breaks the planner',
            'Two panels from web/bench_results.json, 50 fixed start and goal pairs each. Left: goals reached as the model gets noisier. With no error the planner reaches 50 of 50, '
            'with one-step error of 0.24 of a step 49, 0.46 41, 0.69 32 and 1.10 28, against 14 for random actions. Right: with a wall in the middle that the model never saw, '
            'the planner reaches 25 of 50 against 50 of 50 in an open box on the same pairs, and random actions reach 1.')
    frame(f, th)
    head(f, th, 40, 50, 'MODEL ERROR  GOALS REACHED OF 50')
    f.t(40, 78, 'noise added to the predictor, as one-step error in fractions of a step', 'G4', 14, th['ink3'])
    bx, by_, bh, bw = 60, 120, 240, 66
    def Y(v): return by_ + bh - bh * v / 50
    f.path(f'M{bx - 10} {by_ + bh}H{bx + 5 * (bw + 12)}', stroke=th['stroke'], sw=1.4, cap='butt')
    for i, (lab, key) in enumerate(errs):
        v = b[key]['reached']; x = bx + i * (bw + 12)
        f.rect(x, Y(v), bw, by_ + bh - Y(v), fill=th['acc'] if i == 0 else th['violet'], r=6, op=1 if i == 0 else 0.85)
        f.t(x + bw / 2, Y(v) - 10, str(v), 'M6', 16, th['ink'], anchor='middle')
        f.t(x + bw / 2, by_ + bh + 24, lab, 'M4', 14, th['ink2'], anchor='middle')
    rr = b['random']['reached']
    f.path(f'M{bx - 10} {fmt(Y(rr))}H{bx + 5 * (bw + 12) + 4}', stroke=th['red'], sw=1.8, dash='5 5', cap='butt')
    f.t(bx + 5 * (bw + 12) + 12, Y(rr) + 5, 'random actions: %d' % rr, 'M4', 13, th['red'])
    f.t(bx, by_ + bh + 54, 'one-step error', 'M4', 12.5, th['ink3'])
    f.path('M690 36V430', stroke=th['stroke'], sw=1.2)
    px = 722
    head(f, th, px, 50, 'A WALL IN THE MIDDLE  GOALS REACHED OF 50')
    f.t(px, 78, 'same pairs, start and goal on opposite sides. The model never saw a wall.', 'G4', 14, th['ink3'])
    bw2 = 112
    for i, (lab, key, col) in enumerate(wall):
        v = b[key]['reached']; x = px + 8 + i * (bw2 + 20)
        f.rect(x, Y(v), bw2, by_ + bh - Y(v), fill=col, r=6, op=0.9)
        f.t(x + bw2 / 2, Y(v) - 10, str(v), 'M6', 16, th['ink'], anchor='middle')
        for k, line in enumerate(lab.replace('Wall, ', 'Wall,|').split('|')):
            f.t(x + bw2 / 2, by_ + bh + 24 + k * 19, line.strip(), 'M4', 13.5, th['ink2'], anchor='middle')
    f.path(f'M{px - 2} {by_ + bh}H{px + 8 + 4 * (bw2 + 20) - 12}', stroke=th['stroke'], sw=1.4, cap='butt')
    f.lines(px, 444, 'The model imagines an empty box, so the plan heads straight for the goal. Planning around the wall has not been tried.', 'G4', 14, th['ink3'], 500, 19)
    return f.svg()

# ------------------------------------------------------------------ gates
def gates(tid):
    th = TH[tid]
    f = Fig(1280, 400, th, 'Prediction beats standing still',
            'Left: next-latent error of the learned predictor as a share of the error from predicting no change. The vector model is at 0.17 and the image model at 0.12, '
            'where lower is better and 1.0 means no better than the no-change baseline. Right: for the image model, the same ratio for an imagined rollout of 4 steps is 0.45 and of 12 steps is 0.94, '
            'so imagination drifts toward no better than standing still by 12 steps. Values are from the README gate tables.')
    frame(f, th)
    head(f, th, 40, 50, 'NEXT-LATENT ERROR, SHARE OF THE NO-CHANGE BASELINE')
    f.t(40, 78, 'lower is better, 1.0 means no better than predicting no change', 'G4', 14, th['ink3'])
    def bar(x, y, w, v, col, lab, val, sub_):
        f.rect(x, y, w, 30, fill=th['surf2'], r=6)
        f.rect(x, y, w * v, 30, fill=col, r=6)
        f.t(x, y - 12, lab, 'G6', 17, th['ink'])
        f.t(x + w + 14, y + 21, val, 'M6', 17, th['ink'])
        f.t(x + w + 70, y + 21, sub_, 'M4', 13, th['ink3'])
    bw = 360
    bar(40, 130, bw, 0.17, th['acc'], 'Vector model, one step', '0.17', '')
    bar(40, 210, bw, 0.12, th['violet'], 'Image model, one step', '0.12', '')
    f.path(f'M{40 + bw} 112V260', stroke=th['stroke'], sw=1.4, dash='3 5', cap='butt')
    f.t(40 + bw, 284, '1.0', 'M4', 13, th['ink3'], anchor='middle')
    f.lines(40, 330, 'Held out data, enforced as tests in tests/test_gates.py and tests/test_gates_image.py.', 'G4', 14, th['ink3'], 500, 19)
    f.path('M660 36V360', stroke=th['stroke'], sw=1.2)
    px = 700
    head(f, th, px, 50, 'IMAGE MODEL, IMAGINED ROLLOUT')
    f.t(px, 78, 'same ratio, compounded over the rollout', 'G4', 14, th['ink3'])
    for i, (lab, v) in enumerate((('4 steps', 0.45), ('12 steps', 0.94))):
        bar(px, 130 + i * 80, bw, v, th['violet'] if i == 0 else th['red'], 'Horizon ' + lab, '%.2f' % v, '')
    f.path(f'M{px + bw} 112V260', stroke=th['stroke'], sw=1.4, dash='3 5', cap='butt')
    f.lines(px, 300, 'By 12 steps the imagined path is barely better than standing still, so the planner replans every step.', 'G4', 14.5, th['ink3'], 500, 20)
    return f.svg()

FIGS = {'hero': hero, 'meters': meters, 'flow': flow, 'seeds': seeds, 'limits': limits, 'gates': gates}

if __name__ == '__main__':
    for name, fn in FIGS.items():
        for tid in ('light', 'dark'):
            with open(os.path.join(OUT, f'{name}-{tid}.svg'), 'w', encoding='utf-8', newline='\n') as fh:
                fh.write(fn(tid))
        print('ok', name)
