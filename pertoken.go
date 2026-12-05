package main

import (
	"math"
	"time"
)

type stream struct {
	request
	index int
	last  time.Duration
}

type queue struct {
	pending []request
	batch   []stream
	ready   time.Duration
	quota   time.Duration
	left    time.Duration
}

type step struct {
	id            int
	gpu           int
	start         time.Duration
	duration      time.Duration
	slack         time.Duration
	prefill       bool
	continueModel bool
}

func (q *queue) work(now time.Duration, t timing) (time.Duration, time.Duration, bool) {
	deadline := time.Duration(math.MaxInt64)
	for _, r := range q.batch {
		deadline = min(deadline, r.deadline(r.index, r.last, t))
	}
	if len(q.pending) > 0 && len(q.batch) < 8 {
		r := q.pending[0]
		prefill := t.prefill(r.prompt)
		if now+prefill+t.token <= deadline || len(q.batch) == 0 {
			return prefill, r.at + t.ttft - t.token, true
		}
	}
	return t.token, deadline, false
}

func choose(queues []queue, p *pool, cursor int, now time.Duration, t timing) step {
	best := step{id: -1}
	for offset := range queues {
		id := (cursor + offset) % len(queues)
		q := &queues[id]
		if q.ready > now || len(q.batch)+len(q.pending) == 0 {
			continue
		}
		gpu, start := p.pick(id, now, false)
		if gpu < 0 {
			continue
		}
		duration, deadline, prefill := q.work(start, t)
		candidate := step{id: id, gpu: gpu, start: start, duration: duration,
			slack: deadline - start - duration, prefill: prefill,
			continueModel: q.left > 0 && p.gpus[gpu].model == id}
		if best.id < 0 || candidate.slack < min(best.slack, t.token) ||
			best.slack >= t.token && candidate.continueModel && !best.continueModel {
			best = candidate
		}
	}
	return best
}

func perToken(w workload, p *pool, t timing) result {
	if p.cost >= max(t.ttft, t.tbt) {
		p.prefetch = false
		return perRequest(w, p, t)
	}
	var s tally
	hold := p.cost >= t.tbt/2-t.token
	queues := make([]queue, len(w.models))
	for id, m := range w.models {
		weight := math.Round(2 * math.Sqrt(m.weight/w.models[0].weight))
		queues[id].quota = (1 + time.Duration(weight)) * t.token
	}
	cursor, next := 0, 0
	const never = time.Duration(math.MaxInt64)
	for now := time.Duration(0); now < never; {
		for next < len(w.requests) && w.requests[next].at <= now {
			r := w.requests[next]
			if w.models[r.model].gpus <= len(p.gpus) {
				q := &queues[r.model]
				q.pending = append(q.pending, r)
			}
			next++
		}
		for work := choose(queues, p, cursor, now, t); work.id >= 0; work = choose(queues, p, cursor, now, t) {
			q := &queues[work.id]
			q.ready = p.run(work.id, work.gpu, work.start, work.duration)
			if work.prefill {
				q.batch = append(q.batch, stream{request: q.pending[0]})
				q.pending = q.pending[1:]
			} else {
				live := q.batch[:0]
				for _, r := range q.batch {
					s.token(r.request, r.index, r.last, q.ready, t)
					r.index++
					r.last = q.ready
					if r.index < r.output {
						live = append(live, r)
					}
				}
				q.batch = live
			}
			if !work.continueModel {
				q.left = q.quota
			}
			q.left -= work.duration
			cursor = work.id
			if q.left <= 0 || len(q.pending)+len(q.batch) == 0 {
				q.left = 0
				cursor = (work.id + 1) % len(queues)
			}
			for i := work.gpu; i < work.gpu+w.models[work.id].gpus; i++ {
				p.gpus[i].held = hold && len(q.batch) > 0
			}
		}
		event := never
		if next < len(w.requests) {
			event = w.requests[next].at
		}
		for _, g := range p.gpus {
			if g.free > now {
				event = min(event, g.free)
			}
		}
		now = event
	}
	r := s.result(w, p)
	if p.cost == 0 && r.onTime < w.tokens-w.tokens/100 {
		whole := perRequest(w, newPool(len(p.gpus), w.models, 0, false), t)
		if whole.onTime > r.onTime {
			return whole
		}
	}
	return r
}
