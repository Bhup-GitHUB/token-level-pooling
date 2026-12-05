package main

func dedicatedFloor(models []model) int {
	count := 0
	for _, m := range models {
		count += m.gpus
	}
	return count
}

func dedicated(w workload, p *pool, t timing) result {
	p.pinned = make([][]int, len(w.models))
	requests := make([]int, len(w.models))
	for _, r := range w.requests {
		requests[r.model]++
	}
	var next int
	for _, width := range []int{4, 1} {
		for id, m := range w.models {
			if m.gpus == width {
				p.pinned[id] = append(p.pinned[id], next)
				next += width
			}
		}
	}
	for next < len(p.gpus) {
		best, weight := -1, 0.0
		for id, m := range w.models {
			load := m.weight / float64(len(p.pinned[id]))
			if len(p.pinned[id]) < requests[id] && load > weight {
				best, weight = id, load
			}
		}
		if best < 0 || w.models[best].gpus > len(p.gpus)-next {
			break
		}
		p.pinned[best] = append(p.pinned[best], next)
		next += w.models[best].gpus
	}
	for id, starts := range p.pinned {
		for _, start := range starts {
			for i := range p.gpus[start : start+w.models[id].gpus] {
				p.load(&p.gpus[start+i], id)
			}
		}
	}
	return perRequest(w, p, t)
}
