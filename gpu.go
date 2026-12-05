package main

import (
	"slices"
	"time"
)

type gpu struct {
	model    int
	resident []int
	peak     int
	free     time.Duration
	busy     time.Duration
	held     bool
}

type pool struct {
	gpus     []gpu
	models   []model
	pinned   [][]int
	cost     time.Duration
	prefetch bool
	switches int
}

func newPool(count int, models []model, cost time.Duration, prefetch bool) *pool {
	p := &pool{gpus: make([]gpu, count), models: models, cost: cost, prefetch: prefetch}
	for i := range p.gpus {
		p.gpus[i].model = -1
	}
	return p
}

func slots(m model) int {
	if m.gpus == 4 {
		return 3
	}
	return 1
}

func (p *pool) load(g *gpu, id int) {
	if g.model == id {
		return
	}
	if i := slices.Index(g.resident, id); i >= 0 {
		g.resident = slices.Delete(g.resident, i, i+1)
	}
	used := slots(p.models[id])
	for _, old := range g.resident {
		used += slots(p.models[old])
	}
	for used > 4 {
		used -= slots(p.models[g.resident[0]])
		g.resident = g.resident[1:]
	}
	g.resident = append(g.resident, id)
	g.peak = max(g.peak, len(g.resident))
	g.model = id
}

func (p *pool) change(group []gpu, id int) (time.Duration, bool, bool) {
	changed, warm := false, true
	for _, g := range group {
		changed = changed || g.model >= 0 && g.model != id
		warm = warm && slices.Contains(g.resident, id)
	}
	if !changed {
		return 0, false, warm
	}
	if p.prefetch && p.switches%2 == 1 {
		return 0, true, warm
	}
	return p.cost, true, warm
}

func (p *pool) pick(id int, at time.Duration, wait bool) (int, time.Duration) {
	width := p.models[id].gpus
	best, bestRank := -1, 0
	var bestReady time.Duration
	groups := len(p.gpus) / width
	if p.pinned != nil {
		groups = len(p.pinned[id])
	}
	for i := 0; i < groups; i++ {
		start := i * width
		if width == 4 {
			start = (groups - 1 - i) * width
		}
		if p.pinned != nil {
			start = p.pinned[id][i]
		}
		group := p.gpus[start : start+width]
		ready := at
		held := false
		for _, g := range group {
			ready = max(ready, g.free)
			held = held || g.held && g.model != id
		}
		if !wait && (ready > at || held) {
			continue
		}
		cost, changed, warm := p.change(group, id)
		if ready == at && !changed && group[0].model == id {
			return start, at
		}
		ready += cost
		rank := 0
		if !changed {
			rank = 2
		} else if warm && p.prefetch {
			rank = 1
		}
		if best < 0 || ready < bestReady || ready == bestReady && rank > bestRank {
			best, bestReady, bestRank = start, ready, rank
		}
	}
	return best, bestReady
}

func (p *pool) run(id, start int, at, work time.Duration) time.Duration {
	group := p.gpus[start : start+p.models[id].gpus]
	cost, changed, _ := p.change(group, id)
	if changed {
		p.switches++
	}
	end := at + work
	for i := range group {
		p.load(&group[i], id)
		group[i].free = end
		group[i].busy += cost + work
	}
	return end
}

type timing struct {
	prefillRate float64
	token       time.Duration
	ttft        time.Duration
	tbt         time.Duration
}

func (t timing) prefill(prompt int) time.Duration {
	return max(1, time.Duration(float64(prompt)*float64(time.Second)/t.prefillRate))
}

func (r request) deadline(index int, last time.Duration, t timing) time.Duration {
	limit := r.at + t.ttft + time.Duration(index)*t.tbt
	if index > 0 {
		return min(limit, last+t.tbt)
	}
	return limit
}
