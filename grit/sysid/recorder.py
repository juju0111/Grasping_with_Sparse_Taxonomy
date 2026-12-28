"""recorder.py — generic recorder that gathers several data streams into one episode and saves it as a single npz.

Simple start → add → stop_and_save flow with drop counting and timestamped file names, independent of the
data source:

  * **Streams** — sources with different rates (50 Hz command ticks, real-robot encoder packets, cameras ...)
    are buffered separately by name. Each stream has its own time array `t`, so different periods are kept
    as they are (alignment is left to the analysis stage).
  * **Fields** — the keywords of `add(stream, **fields)` are the fields. The first sample fixes shape/dtype and
    later samples are checked against it (a shape change raises ValueError right away — this prevents silently
    saving broken arrays).
  * **Events** — `event(name, **info)` leaves timeline markers such as mode switches or key presses.
  * **Thread safety** — internal lock. `add` may be called from an asynchronous receiver thread.

Usage:
    dc = EpisodeRecorder('data/robot', prefix='episode')
    dc.start(meta={'robot': 'my_robot'})              # → stamp 'YYYYmmdd_HHMMSS'
    dc.add('robot', q=q_enc)                          # t omitted = time.time()
    dc.add('tick', t=t_now, q_cmd=q_cmd, mode=1)
    dc.event('real_drive', on=True)
    path = dc.stop_and_save(note='test')              # npz + .json (meta) with the same name
    ep = EpisodeRecorder.load(path)                   # ep['streams']['robot']['q'] ...

npz key convention: `<stream>/<field>` (e.g. `robot/t`, `robot/q`, `tick/q_cmd`); events are `events/t` ·
`events/name` · `events/info` (json strings); plus `meta` (json string). Readable with numpy alone — analysis
does not need this module.
"""
from __future__ import annotations

import glob
import json
import os
import threading
import time
from datetime import datetime

import numpy as np

MIN_SAMPLES = 10


def _jsonable(x):
    """Make meta/event info json-serializable — numpy arrays, scalars, paths etc. to basic types."""
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


class _Stream:
    """Buffer of one stream — per-field lists + times + shape/dtype fixed by the first sample."""

    def __init__(self, name):
        self.name = name
        self.t = []
        self.fields = {}      # field → list
        self.spec = {}        # field → (shape, dtype)
        self.n_drop = 0

    def add(self, t, fields):
        if not self.spec:                                   # the first sample defines the schema
            for k, v in fields.items():
                a = np.asarray(v)
                self.spec[k] = (a.shape, a.dtype)
                self.fields[k] = []
        elif set(fields) != set(self.spec):
            raise ValueError('[EpisodeRecorder] stream %r field set mismatch: %s vs first %s'
                             % (self.name, sorted(fields), sorted(self.spec)))
        for k, v in fields.items():
            a = np.asarray(v)
            shape, dtype = self.spec[k]
            if a.shape != shape:
                raise ValueError('[EpisodeRecorder] %s/%s shape %s != first %s'
                                 % (self.name, k, a.shape, shape))
            self.fields[k].append(a.astype(dtype, copy=True))
        self.t.append(float(t))

    def __len__(self):
        return len(self.t)

    def elapsed(self):
        return (self.t[-1] - self.t[0]) if len(self.t) > 1 else 0.0

    def rate(self):
        e = self.elapsed()
        return (len(self.t) - 1) / e if e > 1e-9 else 0.0

    def arrays(self):
        out = {'t': np.asarray(self.t, np.float64)}
        for k, lst in self.fields.items():
            shape, dtype = self.spec[k]
            out[k] = np.stack(lst) if lst else np.zeros((0,) + shape, dtype)
        return out


class EpisodeRecorder:
    """Gather several streams into one episode and save it as a single npz (see the module docstring)."""

    def __init__(self, save_dir, prefix='episode', min_samples=MIN_SAMPLES,
                 max_samples=None, verbose=True):
        """save_dir   : output folder (created if missing)
        prefix     : file name `<prefix>_<stamp>.npz`
        min_samples: nothing is saved if the longest stream is shorter than this (guards against an accidental save)
        max_samples: per-stream cap — beyond it the stream stops growing and samples count as drops (memory guard, None=unlimited)"""
        self.save_dir = str(save_dir)
        self.prefix = str(prefix)
        self.min_samples = int(min_samples)
        self.max_samples = None if max_samples is None else int(max_samples)
        self.verbose = bool(verbose)
        os.makedirs(self.save_dir, exist_ok=True)
        self.recording = False
        self.paused = False
        self.saved = []           # saved paths (accumulated over the session)
        self._lock = threading.Lock()
        self._reset()

    # ─────────────────────────────── state ───────────────────────────────
    def _reset(self):
        self.streams = {}
        self.events = []          # (t, name, info)
        self.meta = {}
        self.stamp = None
        self.t_start = None
        self.t_stop = None

    @property
    def active(self):
        """Whether add() actually buffers right now (recording and not paused)."""
        return self.recording and not self.paused

    def n(self, stream=None):
        """Number of samples in stream. None = the longest stream."""
        with self._lock:
            if stream is not None:
                return len(self.streams[stream]) if stream in self.streams else 0
            return max((len(s) for s in self.streams.values()), default=0)

    @property
    def elapsed(self):
        if self.t_start is None:
            return 0.0
        return (self.t_stop if self.t_stop is not None else time.time()) - self.t_start

    def rate(self, stream):
        with self._lock:
            return self.streams[stream].rate() if stream in self.streams else 0.0

    def status_str(self, streams=None):
        """One HUD line — ASCII only (safe for overlay fonts without non-ASCII glyphs)."""
        if not self.recording:
            if self.n() > 0:
                return 'stopped - %d samples unsaved ([S] save)' % self.n()
            return 'off - [C] to start (saved %d)' % len(self.saved)
        with self._lock:
            names = streams or list(self.streams)
            parts = ['%s %d @%.0fHz%s' % (s, len(self.streams[s]), self.streams[s].rate(),
                                          (' drop %d' % self.streams[s].n_drop)
                                          if self.streams[s].n_drop else '')
                     for s in names if s in self.streams]
        return '%s%.1f s | %s' % ('PAUSED ' if self.paused else 'REC ', self.elapsed,
                                  ' | '.join(parts) or 'no data yet')

    # ─────────────────────────────── recording ───────────────────────────────
    def start(self, meta=None, stamp=None):
        """Start a new episode (any previous unsaved buffer is discarded). → stamp (file-name time)."""
        with self._lock:
            self._reset()
            self.stamp = stamp or datetime.now().strftime('%Y%m%d_%H%M%S')
            self.meta = dict(meta or {})
            self.t_start = time.time()
            self.recording = True
            self.paused = False
        if self.verbose:
            print('[EpisodeRecorder] start %s_%s' % (self.prefix, self.stamp))
        return self.stamp

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def add(self, stream, t=None, **fields):
        """One sample. Ignored (False) when not recording. Empty fields or a None value count as a drop."""
        if not self.active:
            return False
        with self._lock:
            s = self.streams.get(stream)
            if s is None:
                s = self.streams[stream] = _Stream(stream)
            if (not fields or any(v is None for v in fields.values())
                    or (self.max_samples is not None and len(s) >= self.max_samples)):
                s.n_drop += 1
                return False
            s.add(time.time() if t is None else t, fields)
        return True

    def drop(self, stream):
        """Explicit drop (e.g. tracking lost) — only increments the counter."""
        if not self.active:
            return
        with self._lock:
            s = self.streams.get(stream)
            if s is None:
                s = self.streams[stream] = _Stream(stream)
            s.n_drop += 1

    def event(self, name, t=None, **info):
        """Timeline marker (mode switch etc.). Only kept while recording."""
        if not self.recording:
            return
        with self._lock:
            self.events.append((time.time() if t is None else float(t), str(name), _jsonable(info)))

    def update_meta(self, **kw):
        with self._lock:
            self.meta.update(kw)

    def stop(self):
        """Stop recording only (the buffer is kept — finish with save()/discard())."""
        if self.recording:
            self.recording = False
            self.paused = False
            self.t_stop = time.time()

    def discard(self):
        """Discard the current buffer."""
        n = self.n()
        self.stop()
        with self._lock:
            self._reset()
        if self.verbose:
            print('[EpisodeRecorder] discard (%d samples)' % n)

    def arrays(self, stream):
        """What has been recorded so far as arrays, also while recording (a copy for live analysis)."""
        with self._lock:
            return self.streams[stream].arrays() if stream in self.streams else None

    def save(self, path=None, **extra):
        """Buffer → npz (+ .json meta with the same name). Atomic replace (tmp→rename). → path | None (too short).
        extra: arrays/values added to the npz as they are (e.g. joint_names=np.array(names))."""
        self.stop()
        with self._lock:
            n_max = max((len(s) for s in self.streams.values()), default=0)
            if n_max < self.min_samples:
                if self.verbose:
                    print('[EpisodeRecorder] %d samples — too short, not saved (min %d)'
                          % (n_max, self.min_samples))
                return None
            stamp = self.stamp or datetime.now().strftime('%Y%m%d_%H%M%S')
            if path is None:                                 # do not overwrite when saving twice within the same second
                path = os.path.join(self.save_dir, '%s_%s.npz' % (self.prefix, stamp))
                k = 1
                while os.path.exists(path):
                    path = os.path.join(self.save_dir, '%s_%s_%d.npz' % (self.prefix, stamp, k))
                    k += 1
            streams = {name: s.arrays() for name, s in self.streams.items()}
            n_drop = {name: s.n_drop for name, s in self.streams.items()}
            events = list(self.events)
            meta = dict(self.meta, stamp=stamp, prefix=self.prefix, t_start=self.t_start,
                        t_stop=self.t_stop)
        meta = self.write_episode(path, streams, events, meta, extra, n_drop=n_drop)
        self.saved.append(path)
        if self.verbose:
            print('[EpisodeRecorder] saved %s' % path)
            self.print_summary(meta, events)
        with self._lock:
            self._reset()
        return path

    @staticmethod
    def write_episode(path, streams, events, meta, extra=None, n_drop=None):
        """Episode dict → npz (+ .json with the same name). The single writer shared by EpisodeRecorder.save and episode-editing tools.
        streams: {stream: {'t': (N,), field: (N, ...)}} / events: [(t, name, info)] / meta: dict (the streams summary is recomputed here)
        Atomic replace (tmp→rename) — a crash while overwriting never leaves a half-written original. → the saved meta."""
        n_drop = n_drop or {}
        old_summary = (meta or {}).get('streams', {}) if isinstance((meta or {}).get('streams'), dict) else {}
        data, summary = {}, {}
        for name, arr in streams.items():
            t = np.asarray(arr['t'], np.float64)
            for k, v in arr.items():
                data['%s/%s' % (name, k)] = np.asarray(v)
            el = float(t[-1] - t[0]) if len(t) > 1 else 0.0
            summary[name] = dict(n=int(len(t)), rate_hz=(len(t) - 1) / el if el > 1e-9 else 0.0,
                                 elapsed_s=el,
                                 n_drop=int(n_drop.get(name, old_summary.get(name, {}).get('n_drop', 0))),
                                 fields={k: dict(shape=list(np.asarray(v).shape[1:]),
                                                 dtype=str(np.asarray(v).dtype))
                                         for k, v in arr.items() if k != 't'})
        data['events/t'] = np.array([e[0] for e in events], np.float64)
        data['events/name'] = np.array([e[1] for e in events], dtype=str)
        data['events/info'] = np.array([json.dumps(_jsonable(e[2]), ensure_ascii=False)
                                        for e in events], dtype=str)
        meta = _jsonable(dict(meta or {}, streams=summary, n_events=len(events),
                              saved_local=datetime.now().isoformat(timespec='seconds')))
        data['meta'] = np.array(json.dumps(meta, ensure_ascii=False))
        for k, v in (extra or {}).items():
            data[k] = np.asarray(v)
        tmp = path[:-4] + '.tmp.npz'
        np.savez(tmp, **data)
        os.replace(tmp, path)
        with open(path[:-4] + '.json', 'w') as f:
            json.dump(meta, f, indent=1, ensure_ascii=False)
        return meta

    @staticmethod
    def print_summary(meta, events=()):
        for name, sm in meta['streams'].items():
            print('    %-10s %6d samples  %.1f s @ %.1f Hz  drop %d  fields %s' % (
                name, sm['n'], sm['elapsed_s'], sm['rate_hz'], sm['n_drop'],
                ', '.join('%s%s' % (k, tuple(f['shape'])) for k, f in sm['fields'].items())))
        if events:
            print('    events     %d (%s)' % (len(events), ', '.join(sorted({e[1] for e in events}))))

    def stop_and_save(self, **extra):
        """Stop and save in one call."""
        return self.save(**extra)

    @staticmethod
    def update_saved_meta(path, **kw):
        """Add/update entries in the meta of an already saved episode — fixes both the meta inside the npz and the .json sidecar
        (to attach analysis results computed after saving without a separate file). Arrays untouched, atomic replace. → the updated meta."""
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        meta = json.loads(str(data['meta']))
        meta.update(_jsonable(kw))
        data['meta'] = np.array(json.dumps(meta, ensure_ascii=False))
        tmp = path[:-4] + '.tmp.npz'
        np.savez(tmp, **data)
        os.replace(tmp, path)
        with open(path[:-4] + '.json', 'w') as f:
            json.dump(meta, f, indent=1, ensure_ascii=False)
        return meta

    # ─────────────────────────────── reading ───────────────────────────────
    @staticmethod
    def load(path):
        """npz → {'meta', 'streams': {stream: {field: arr}}, 'events': [(t, name, info)], 'extra': {...}, 'path'}."""
        z = np.load(path, allow_pickle=False)
        streams, extra = {}, {}
        for k in z.files:
            if k == 'meta' or k.startswith('events/'):
                continue
            if '/' in k:
                s, f = k.split('/', 1)
                streams.setdefault(s, {})[f] = z[k]
            else:
                extra[k] = z[k]
        events = [(float(t), str(n), json.loads(str(i)))
                  for t, n, i in zip(z['events/t'], z['events/name'], z['events/info'])]
        return dict(meta=json.loads(str(z['meta'])), streams=streams, events=events,
                    extra=extra, path=path)

    @staticmethod
    def list_episodes(save_dir, prefix='episode'):
        """Saved episode paths (newest first). Names with extra dots (`.tmp.npz` · camera sidecars `.<cam>.frames.npz`) are excluded."""
        return sorted((p for p in glob.glob(os.path.join(save_dir, '%s_*.npz' % prefix))
                       if '.' not in os.path.basename(p)[:-4]), reverse=True)


__all__ = ['EpisodeRecorder', 'DataCollector', 'MIN_SAMPLES']

DataCollector = EpisodeRecorder
