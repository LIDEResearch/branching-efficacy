"""Design calculator: one design (b, p, n0, operating conditions, properties) -> Branching Efficacy and its factors,
with the cross-section of the design at the rim, drawn to scale from the inputs, the disk with its channels and computational domain, the disk temperature
field of the finite-element solution and a section along one flow path."""
import json, os, queue, sys, threading, traceback, webbrowser
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from . import __version__, APP_NAME, PAPER
from . import scripts as S
from .cli import evaluate_design, REPORT, UNITS, HELP

LABELS = dict(R='Disk radius R', V='Channel volume V', t='Disk thickness t', Re='Inlet Reynolds number Re', k='Disk conductivity k',
              kf='Fluid conductivity k_f', cp='Fluid specific heat c_p', mu='Fluid viscosity mu', rho='Fluid density rho')
FULL_DISC_MAX_N0 = 24          # above this, the temperature field is drawn on one sector only

def tree_segments(b, p, n0):
    """(level, x0, y0, x1, y1, kind) of every channel of the full tree, in units of R (as treedraw.py); kind 'o' outer, 'c' central."""
    from mbrsfs.geometry import geometry
    from mbrsfs.thermal import _tree
    S_ = []
    for sg in _tree(geometry(b, p, n0), p):
        (ra, ta), (re, te) = sg['a'], sg['e']
        for sgn in ((1, -1) if (abs(ta) > 1e-12 or abs(te) > 1e-12) else (1,)):
            for k in range(n0):
                r0 = 2*np.pi*k/n0
                S_.append((sg['level'], ra*np.cos(sgn*ta+r0), ra*np.sin(sgn*ta+r0), re*np.cos(sgn*te+r0), re*np.sin(sgn*te+r0), sg['kind']))
    return S_

def field(b, p, n0, P, nu, friction):
    from mbrsfs.geometry import geometry
    from mbrsfs.hydraulics import design
    from mbrsfs.thermal import solve
    hyd = design(geometry(b, p, n0), P); f = solve(b, p, n0, hyd, P, nu=nu, field=True); f['hyd'] = hyd
    return f

def flow_path(f, P, nu):
    """Wall and stream temperature and local Nu along one flow path, inlet to rim, taking the upper branch at every
    branching (as Fig. N4 of the paper, make_figures_numerical.py). Returns s/R, T~w, T~f, Nu, level and the path nodes."""
    from mbrsfs.thermal import nu_developing
    m = f['mesh']; X = m['X']; loc = {n: j for j, n in enumerate(f['chn'])}; nxt = {}
    for i, (a_, b_) in enumerate(m['ea']): nxt.setdefault(a_, []).append((b_, i))
    cls = {(c['level'], c['kind']): c for c in f['hyd']['classes']}; Pr = P['mu']*P['cp']/P['kf']
    node = m['inlet']; s = [0.0]; Tw = [f['T'][node]]; Tf = [f['Tf'][loc[node]]]; lev = [0]; Nu = [np.nan]; nodes = [node]
    while node in nxt:
        b_, i = max(nxt[node], key=lambda t: X[t[0], 1]); l = int(m['lev'][m['cid'][i]]); c = cls[(l, str(m['kind'][m['cid'][i]]))]
        s.append(s[-1] + float(np.hypot(*(X[b_]-X[node])))); Tw.append(f['T'][b_]); Tf.append(f['Tf'][loc[b_]]); lev.append(l)
        if nu == 'developing': Nu.append(float(nu_developing(m['sb'][i]*P['R']/(c['d']*c['Re']*Pr), Pr)))
        else: Nu.append(4.364 if nu == 'fd' else float(nu))
        node = b_; nodes.append(node)
    return np.array(s), np.array(Tw), np.array(Tf), np.array(Nu), np.array(lev), X[nodes]

class App:
    def __init__(self, root):
        from mbrsfs import BASE
        self.root = root; self.BASE = BASE; self.result = None; self.q = queue.Queue(); self.busy = False
        root.title(f'{APP_NAME} {__version__}'); root.minsize(1000, 640)
        self._menu(); self._widgets(); self.root.after(100, self._poll)

    # ------------------------------------------------------------ layout
    def _menu(self):
        m = tk.Menu(self.root); self.root.config(menu=m)
        f = tk.Menu(m, tearoff=0); m.add_cascade(label='File', menu=f)
        f.add_command(label='Save results (JSON)...', command=self.save_json)
        f.add_command(label='Save figure...', command=self.save_fig)
        f.add_separator(); f.add_command(label='Quit', command=self.root.destroy)
        h = tk.Menu(m, tearoff=0); m.add_cascade(label='Help', menu=h)
        h.add_command(label='Technical annex (PDF)', command=self.open_annex)
        h.add_command(label='Reproducing the paper', command=self.show_reproduce)
        h.add_command(label='How to cite', command=lambda: self.show_text('How to cite', 'Please cite:\n\n' + PAPER + '\n\n' + self._bundled('CITATION.cff')))
        h.add_command(label='License', command=lambda: self.show_text('License', self._bundled('LICENSE')))
        h.add_command(label='About', command=lambda: messagebox.showinfo('About', f'{APP_NAME} {__version__}\n\n{PAPER}\n\nOpen-source software (MIT license).'))

    def _widgets(self):
        outer = ttk.Frame(self.root, padding=8); outer.pack(fill='both', expand=True)
        left = ttk.Frame(outer); left.pack(side='left', fill='y', padx=(0, 8))
        g = ttk.LabelFrame(left, text='Architecture', padding=6); g.pack(fill='x')
        self.v = {}
        self.v['b'] = tk.StringVar(value='2'); self.v['p'] = tk.StringVar(value='3'); self.v['n0'] = tk.StringVar(value='4')
        self._row(g, 0, 'Branching number b', ttk.Combobox(g, textvariable=self.v['b'], values=('2', '3'), width=10, state='readonly'), '')
        self._row(g, 1, 'Branching levels p', ttk.Spinbox(g, textvariable=self.v['p'], from_=0, to=10, width=10), '0-10')
        self._row(g, 2, 'Initial channels n0', ttk.Spinbox(g, textvariable=self.v['n0'], from_=2, to=360, width=10), '')
        c = ttk.LabelFrame(left, text='Constraints, operation and properties', padding=6); c.pack(fill='x', pady=6)
        for i, (k, val) in enumerate(self.BASE.items()):
            self.v[k] = tk.StringVar(value=f'{val:g}')
            e = ttk.Entry(c, textvariable=self.v[k], width=12); self._row(c, i, LABELS[k], e, UNITS[k])
        o = ttk.LabelFrame(left, text='Model', padding=6); o.pack(fill='x')
        self.v['nu'] = tk.StringVar(value='developing'); self.v['friction'] = tk.StringVar(value='developing')
        self._row(o, 0, 'Nusselt number', ttk.Combobox(o, textvariable=self.v['nu'], values=('developing', 'fd'), width=10, state='readonly'), '')
        self._row(o, 1, 'Friction', ttk.Combobox(o, textvariable=self.v['friction'], values=('developing', 'hp'), width=10, state='readonly'), '')
        ttk.Label(o, text="developing: entrance region (paper)\nfd / hp: fully developed, Hagen-Poiseuille", foreground='#555').grid(row=2, column=0, columnspan=3, sticky='w', pady=(4, 0))
        bt = ttk.Frame(left); bt.pack(fill='x', pady=8)
        self.btn = ttk.Button(bt, text='Evaluate', command=self.evaluate); self.btn.pack(side='left', expand=True, fill='x')
        ttk.Button(bt, text='Reset', command=self.reset).pack(side='left', padx=(6, 0))
        self.root.bind('<Return>', lambda e: self.evaluate())
        self.tv = ttk.Treeview(left, columns=('v',), show='tree', height=len(REPORT)+1)
        self.tv.column('#0', width=250); self.tv.column('v', width=110, anchor='e'); self.tv.pack(fill='both', expand=True)
        self.note = ttk.Label(left, text='', wraplength=360, foreground='#a0522d'); self.note.pack(fill='x', pady=(4, 0))
        self.nb = ttk.Notebook(outer); self.nb.pack(side='left', fill='both', expand=True)
        self.figs = {}; self.canvases = {}
        for key, title, size in (('model', 'Model of the design', (8, 4.6)), ('temp', 'Temperature', (8, 6.6))):
            fr = ttk.Frame(self.nb); self.nb.add(fr, text=title)
            self.figs[key] = Figure(figsize=size, layout='constrained')
            self.canvases[key] = FigureCanvasTkAgg(self.figs[key], master=fr); self.canvases[key].get_tk_widget().pack(fill='both', expand=True)
        self.status = tk.StringVar(value='Set a design and press Evaluate (or Enter). Defaults (and Reset): the baseline conditions of the paper with b = 2, p = 3, n0 = 4 (the worked example of the annex).')
        ttk.Label(self.root, textvariable=self.status, relief='sunken', anchor='w', padding=(6, 2)).pack(side='bottom', fill='x')

    def _row(self, parent, i, label, widget, unit):
        ttk.Label(parent, text=label).grid(row=i, column=0, sticky='w', pady=1)
        widget.grid(row=i, column=1, sticky='ew', padx=4, pady=1); ttk.Label(parent, text=unit, foreground='#555').grid(row=i, column=2, sticky='w')

    # ------------------------------------------------------------ actions
    def reset(self):
        for k, val in self.BASE.items(): self.v[k].set(f'{val:g}')
        self.v['b'].set('2'); self.v['p'].set('3'); self.v['n0'].set('4'); self.v['nu'].set('developing'); self.v['friction'].set('developing')

    def _inputs(self):
        try:
            b, p, n0 = int(self.v['b'].get()), int(self.v['p'].get()), int(self.v['n0'].get())
            P = {k: float(self.v[k].get()) for k in self.BASE}
        except ValueError:
            raise ValueError('Every field must be a number (b, p and n0 integers).')
        return b, p, n0, P, self.v['nu'].get(), self.v['friction'].get()

    def evaluate(self):
        if self.busy: return
        try:
            args = self._inputs()
        except ValueError as e:
            messagebox.showerror('Input', str(e)); return
        self.busy = True; self.btn.state(['disabled']); self.root.config(cursor='watch')
        self.status.set(f'Solving b = {args[0]}, p = {args[1]}, n0 = {args[2]} and its unbranched reference...')
        def work():
            try:
                o = evaluate_design(*args[:4], nu=args[4], friction=args[5]); f = field(args[0], args[1], args[2], args[3], args[4], args[5])
                self.q.put(('ok', args, o, f))
            except Exception as e:
                self.q.put(('err', args, e, traceback.format_exc()))
        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        try:
            while True:
                kind, args, a, b = self.q.get_nowait(); self.busy = False; self.btn.state(['!disabled']); self.root.config(cursor='')
                if kind == 'ok': self.show(args, a, b)
                else:
                    self.status.set('Evaluation failed.'); messagebox.showerror('Evaluation failed', f'{a}\n\n{b[-1500:]}')
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def show(self, args, o, f):
        self.result = o; self.tv.delete(*self.tv.get_children())
        for k, lab, fmt in REPORT: self.tv.insert('', 'end', text=lab, values=(format(o[k], fmt),))
        self.note.config(text='\n'.join('Note: ' + n for n in o['notes']))
        b, p, n0 = args[:3]; self.draw_model(b, p, n0, o, args[3]); self.draw_temperature(b, p, n0, f, o, args[3], args[4])
        self.status.set(f"b = {b}, p = {p}, n0 = {n0}:  Efficacy = {o['eff']:.4f}  (thermal gain {o['gain']:.3f} / pumping ratio {o['Wt']:.3f});  "
                        f"{f['nodes']} mesh nodes")

    def draw_model(self, b, p, n0, o, P):
        """Figure 2 of the paper for this design: (a) cross-section of a channel and the disk (Section 2.4), (b) disk, channels by level
        and the computational domain (half a sector)."""
        from matplotlib.patches import Rectangle, Circle, Wedge, FancyArrowPatch, Polygon
        from matplotlib.collections import PatchCollection
        from mbrsfs.geometry import geometry, feasibility
        from mbrsfs.thermal import R_IN
        fig = self.figs['model']; fig.clear(); gs = fig.add_gridspec(1, 2, width_ratios=(1.35, 1))
        a = fig.add_subplot(gs[0, 0]); d = fig.add_subplot(gs[0, 1])
        for ax in (a, d): ax.set_aspect('equal'); ax.axis('off')
        arrow = lambda ax, p0, p1, col='k', lw=0.8, ms=7: ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=ms, lw=lw, color=col, shrinkA=0, shrinkB=0))
        # (a) cross-section built from the inputs, TO SCALE: cut along the rim between two neighbouring channels
        #     (spacing s = 2 pi R/(n0 b^p), channel diameters of level p, disk thickness t); the disk mid-plane passes through
        #     the channel axes, as in Fig. 2 of the paper (Section 2.4)
        geo = geometry(b, p, n0); t = P['t']; d0 = o['d0']; fe = feasibility(geo, d0, P['R'], t); s = fe['s'][p]   # chord between channel ends
        dA = d0*geo['do'][p]; dB = d0*(geo['dc'][p] if b == 3 and p > 0 else geo['do'][p])     # b = 3: outer and central channels alternate
        fm = lambda v: f'{v:.0f}' if v >= 100 else f'{v:.3g}'                    # mm values without exponents
        mm = 1e3; S, T, DA, DB = s*mm, t*mm, dA*mm, dB*mm; H = max(DA, DB, T)/2; ht = 0.09*S     # ht: height of a text row
        a.axis('on'); a.set_aspect('equal')
        a.add_patch(Rectangle((-0.5*S, -T/2), 2*S, T, fc='0.75', ec='k', lw=0.6, zorder=2))                  # disk
        cfc = '#f2a7a7' if fe['overlap'][p] else '#cfe3f3'                                                    # red: they overlap
        for xc, D in ((0.0, DA), (S, DB)): a.add_patch(Circle((xc, 0), D/2, fc=cfc, ec='k', lw=0.8, alpha=0.85, zorder=3))   # channels
        L = 0.12*S                                                                                             # above: heat flux
        for x in np.linspace(-0.45*S, 1.45*S, 15):
            if min(abs(x), abs(x - S)) > max(DA, DB)/2 + 0.02*S: arrow(a, (x, T/2 + L), (x, T/2 + 0.01*S), col='#D95319', lw=0.7, ms=5)
        y_top = max(T/2 + L, H) + 0.02*S
        a.text(0.5*S, y_top, r"imposed heat flux $q''$", ha='center', va='bottom', fontsize=8.5, color='#D95319')
        y = -max(T/2, H) - 0.05*S                                                                              # below, row by row
        if S - (DA + DB)/2 > 0.3*S:
            for x0, x1 in ((0.42*S, DA/2 + 0.04*S), (0.58*S, S - DB/2 - 0.04*S)): arrow(a, (x0, -T/2 - 0.04*S), (x1, -T/2 - 0.04*S), lw=0.9, ms=6)
            a.text(0.5*S, -T/2 - 0.07*S, 'conduction', ha='center', va='top', fontsize=8.5); y = min(y, -T/2 - 0.07*S - ht)
        lab = ('d_p', 'd_p') if b == 2 or p == 0 else (r'd_{p,\mathrm{out}}', r'd_{p,\mathrm{c}}')
        for xc, D, nm in ((0.0, DA, lab[0]), (S, DB, lab[1])): a.text(xc, y, r'$%s$ = %s mm' % (nm, fm(D)), ha='center', va='top', fontsize=8.5, color='#0072BD')
        y -= ht + 0.05*S
        a.annotate(r'disk, $t$ = %s mm' % fm(T), (1.32*S, -T/2), xytext=(1.32*S, y - 0.02*S), fontsize=8.5, ha='center', va='top', arrowprops=dict(arrowstyle='-', lw=0.5))
        a.annotate('', (0, y), (S, y), arrowprops=dict(arrowstyle='<->', lw=0.6)); a.text(0.5*S, y - 0.02*S, r'$s$ = %s mm' % fm(S), ha='center', va='top', fontsize=8.5)
        a.set_xlim(-0.5*S, 1.5*S); a.set_ylim(y - ht - 0.04*S, y_top + ht + 0.02*S)
        for sp in ('left', 'right', 'top'): a.spines[sp].set_visible(False)
        a.set_yticks([]); a.tick_params(axis='x', labelsize=8)
        a.set_xlabel(f'mm along the rim (to scale);  d0 = {fm(d0*mm)} mm = {d0/t:.3g} t\n'
                     f'd/s = {fe["d_over_s"][p]:.3g} (overlap if > 1);  4(t/s)\u00b2 = {4*(t/s)**2:.2g}  (thin disk when << 1)', fontsize=8.5)
        a.set_title('(a) Cross-section at the rim, from the inputs', fontsize=10)
        # (b) disk, channels by level, computational domain
        cmap = matplotlib.colormaps['tab10']
        d.add_patch(Circle((0, 0), 1, fc='0.93', ec='k', lw=0.8)); d.add_patch(Wedge((0, 0), 1, 0, 180/n0, fc='#fff2b3', ec='#b8860b', lw=0.8, zorder=2))
        segs = tree_segments(b, p, n0); polys = []                          # channels to scale (width d), translucent: overlaps show darker
        for lv, x0, y0, x1, y1, kd in segs:
            w = 0.5*d0/P['R']*(geo['dc'][lv] if kd == 'c' else geo['do'][lv]); L = np.hypot(x1 - x0, y1 - y0)
            nx, ny = -(y1 - y0)/L*w, (x1 - x0)/L*w
            polys.append(Polygon([(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)]))
        d.add_collection(PatchCollection(polys, facecolors=[cmap(s[0] % 10) for s in segs], edgecolors='none', alpha=0.45, zorder=3))
        d.add_collection(LineCollection([[(s[1], s[2]), (s[3], s[4])] for s in segs], colors=[cmap(s[0] % 10) for s in segs],
                                        linewidths=0.5, zorder=3))
        d.add_patch(Circle((0, 0), R_IN, fc='w', ec='k', lw=0.5, zorder=4))
        d.annotate('inlet (hub)', (0, 0), xytext=(-0.5, -0.15), fontsize=8.5, ha='center', va='center', arrowprops=dict(arrowstyle='-', lw=0.5))
        ang = np.pi/(2*n0); d.annotate('computational\ndomain', (0.75*np.cos(ang), 0.75*np.sin(ang)), xytext=(1.2, 0.95), fontsize=8.5, ha='center', va='center',
                                       arrowprops=dict(arrowstyle='-', lw=0.5))
        d.text(0, -1.06, 'insulated rim', fontsize=8.5, ha='center', va='top')
        d.legend(handles=[Line2D([], [], color=cmap(l % 10), lw=max(1.6 - 0.25*l, 0.4), label=f'level {l}') for l in range(p+1)],
                 loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=8, frameon=False)
        d.set_xlim(-1.08, 1.08); d.set_ylim(-1.2, 1.12)
        d.set_title(f'(b) Disk, channels to scale, computational domain\nb = {b}, p = {p}, n0 = {n0}', fontsize=10)
        lv_ = lambda m: f'level{"s" if m.sum() > 1 else ""} ' + ', '.join(map(str, np.flatnonzero(m)))
        bad = ([f'channels overlap at {lv_(fe["overlap"])}'] if fe['overlap'].any() else []) + ([f'L < d at {lv_(fe["short"])}'] if fe['short'].any() else [])
        fig.suptitle('Feasible: no overlap (d ' + chr(8804) + ' s) and L ' + chr(8805) + ' d at every level' if fe['ok'] else 'NOT FEASIBLE: ' + '; '.join(bad),
                     fontsize=10, color='#2e7d32' if fe['ok'] else '#c62828')
        self.canvases['model'].draw_idle()

    def draw_temperature(self, b, p, n0, f, o, P, nu):
        fig = self.figs['temp']; fig.clear(); gs = fig.add_gridspec(2, 2, height_ratios=(1.35, 1))
        a0 = fig.add_subplot(gs[0, 0]); a1 = fig.add_subplot(gs[0, 1]); a2 = fig.add_subplot(gs[1, :])
        for ax in (a0, a1): ax.set_aspect('equal'); ax.axis('off')
        segs = tree_segments(b, p, n0)                                      # layout of the disk, beside its temperature
        a0.add_collection(LineCollection([[(s[1], s[2]), (s[3], s[4])] for s in segs], colors='k',
                                         linewidths=[max(1.6 - 0.25*min(s[0], 4), 0.4) for s in segs], capstyle='round'))
        th = np.linspace(0, 2*np.pi, 400); a0.plot(np.cos(th), np.sin(th), 'k', lw=0.8); a0.set_xlim(-1.06, 1.06); a0.set_ylim(-1.06, 1.06)
        a0.set_title(f'Layout: b = {b}, p = {p}, n0 = {n0}', fontsize=10)
        m = f['mesh']; X = m['X']; tri = m['tri']; T = f['T']
        copies = range(n0) if n0 <= FULL_DISC_MAX_N0 else range(1)
        vmin, vmax = float(T.min()), float(T.max()); pc = None
        for k in copies:
            for sgn in (1, -1):
                c, s = np.cos(2*np.pi*k/n0), np.sin(2*np.pi*k/n0); x, y = X[:, 0], sgn*X[:, 1]
                pc = a1.tripcolor(c*x - s*y, s*x + c*y, tri, T, shading='gouraud', cmap='viridis', vmin=vmin, vmax=vmax, rasterized=True)
        ch = [[(s[1], s[2]), (s[3], s[4])] for s in segs if s[0] <= m['p_res']]
        if n0 > FULL_DISC_MAX_N0:
            lim = np.pi/n0 + 1e-9; ch = [q for q in ch if all(abs(np.arctan2(yy, xx)) <= lim for xx, yy in q)]
        a1.add_collection(LineCollection(ch, colors='w', linewidths=0.6, alpha=0.8))
        a1.plot(o['r_hot']*np.cos(f['th_hot']), o['r_hot']*np.sin(f['th_hot']), 'r+', ms=10, mew=1.5)
        s_, Tw, Tf, Nu, lev, xy = flow_path(f, P, nu)
        a1.plot(xy[:, 0], xy[:, 1], '-', color='k', lw=1.8)                  # the path of the lower panel
        a1.autoscale_view()
        cb = fig.colorbar(pc, ax=a1, fraction=0.046, pad=0.02); cb.set_label(r'$\tilde T = (T - T_0)\,k t/q$', fontsize=9)
        a1.set_title(r'Disk temperature $\tilde T$;  $\tilde T_m = \max\,\tilde T$ = %.4g (+)' % o['Tm'] + ('' if n0 <= FULL_DISC_MAX_N0 else '\n(one sector shown)'), fontsize=10)
        # area-weighted mean of the linear field over the half-sector (= over the disk, by symmetry), and its gap to the peak
        P3 = X[tri]; A = 0.5*np.abs((P3[:, 1, 0] - P3[:, 0, 0])*(P3[:, 2, 1] - P3[:, 0, 1]) - (P3[:, 2, 0] - P3[:, 0, 0])*(P3[:, 1, 1] - P3[:, 0, 1]))
        Tavg = float(np.sum(A*T[tri].mean(axis=1))/np.sum(A)); Tm = o["Tm"]
        a1.text(0.5, -0.03, r'mean $\langle\tilde T\rangle$ = %.4g;   $\tilde T_m - \langle\tilde T\rangle$ = %.4g (%.0f %% of $\tilde T_m$)'
                % (Tavg, Tm - Tavg, 100*(Tm - Tavg)/Tm), transform=a1.transAxes, ha='center', va='top', fontsize=8.5)
        e = int(np.floor(np.log10(max(Tw.max(), Tf.max(), 1e-300)))); sc = 10.0**e      # scale in the label, as Fig. N4 of the paper
        a2.plot(s_, Tw/sc, '-', color='k', lw=1.3, label=r'wall (disk), $\tilde T_w$'); a2.plot(s_, Tf/sc, '-', color='#0072BD', lw=1.3, label=r'stream, $\tilde T_f$')
        for l in range(1, int(lev.max()) + 1):
            a2.axvline(s_[np.argmax(lev == l) - 1], color='0.6', lw=0.6, ls=(0, (3, 2)))
        a2.set_xlim(0, s_[-1]); a2.set_ylim(0, None); a2.set_ylabel(r'$\tilde T$' + (r'$\times 10^{%d}$' % -e if e else ''))
        a2.set_xlabel(r'Distance along the flow path (black line on the map), $s/R$;  dashed: branchings')
        n2 = a2.twinx(); hn, = n2.plot(s_[1:], Nu[1:], '-', color='#D95319', lw=0.9, label='local Nu (right axis)')
        n2.set_ylabel('local Nu', color='#D95319'); n2.tick_params(axis='y', colors='#D95319')
        h, lab = a2.get_legend_handles_labels(); h.append(hn); lab.append(hn.get_label())
        h.append(Line2D([], [], ls="none")); lab.append(r'peak $\tilde T_m$ = %.3g ' % o['Tm'] + ('lies off the path (+)' if o['Tm'] > 1.01*Tw.max() else 'is on the path'))
        a2.legend(h, lab, loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=8, frameon=False, ncol=4, handlelength=1.6)
        self.canvases['temp'].draw_idle()

    def save_json(self):
        if not self.result: messagebox.showinfo('Save', 'Evaluate a design first.'); return
        fn = filedialog.asksaveasfilename(defaultextension='.json', filetypes=[('JSON', '*.json')],
                                          initialfile=f"design_b{self.result['b']}_p{self.result['p']}_n0{self.result['n0']}.json")
        if fn:
            json.dump(dict(self.result, software=f'{APP_NAME} {__version__}'), open(fn, 'w'), indent=2); self.status.set(f'Saved {fn}')

    def save_fig(self):
        """Saves the figures of both tabs: <name>_model.<ext> and <name>_temperature.<ext>."""
        if not self.result: messagebox.showinfo('Save', 'Evaluate a design first.'); return
        r = self.result
        fn = filedialog.asksaveasfilename(defaultextension='.pdf', filetypes=[('PDF', '*.pdf'), ('PNG', '*.png'), ('SVG', '*.svg')],
                                          initialfile=f"design_b{r['b']}_p{r['p']}_n0{r['n0']}.pdf")
        if not fn: return
        base, ext = os.path.splitext(fn); ext = ext or '.pdf'; out = []
        for key, tag in (('model', 'model'), ('temp', 'temperature')):
            self.figs[key].savefig(f'{base}_{tag}{ext}', dpi=300); out.append(os.path.basename(f'{base}_{tag}{ext}'))
        self.status.set(f'Saved {out[0]} and {out[1]} in {os.path.dirname(fn)}')

    def open_annex(self):
        p = S.annex_pdf()
        if not p: messagebox.showinfo('Technical annex', 'TechnicalAnnex.pdf is not in this build.'); return
        if sys.platform == 'win32': os.startfile(p)
        else: webbrowser.open('file://' + p)

    def show_reproduce(self):
        exe = ('branching-efficacy-cli.exe' if sys.platform == 'win32' else
               'BranchingEfficacy.app/Contents/MacOS/BranchingEfficacy') if S.frozen() else 'python -m branching_efficacy'
        self.show_text('Reproducing the paper', f"""The results, statistics and figures of the paper are reproduced from a terminal:

  {exe} list                      the scripts and what they produce
  {exe} reproduce                 everything (about 1.5 h on two cores)
  {exe} reproduce --stage verify  verification and validation only (minutes)
  {exe} run worked_example.py     one script
  {exe} evaluate --b 2 --p 3 --n0 4 --json

Outputs go to ./branching-efficacy-output (option --workdir).
The Technical annex (Help menu) documents the model, the numerics and the checks.""")

    def show_text(self, title, text):
        w = tk.Toplevel(self.root); w.title(title); t = tk.Text(w, wrap='word', width=90, height=28, font=('Courier', 10))
        t.insert('1.0', text); t.config(state='disabled'); t.pack(fill='both', expand=True, padx=6, pady=6)

    def _bundled(self, name):
        p = os.path.join(S.bundle_dir(), name)
        return open(p, encoding='utf-8').read() if os.path.exists(p) else f'{name} not found.'

def main():
    root = tk.Tk()
    try:
        ttk.Style().theme_use('vista' if sys.platform == 'win32' else ('aqua' if sys.platform == 'darwin' else 'clam'))
    except tk.TclError:
        pass
    App(root); root.mainloop()
