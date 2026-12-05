package main

import "time"

func perRequest(w workload, p *pool, t timing) result {
	var s tally
	for _, r := range w.requests {
		gpu, start := p.pick(r.model, r.at, true)
		if gpu < 0 {
			continue
		}
		prefill := t.prefill(r.prompt)
		p.run(r.model, gpu, start, prefill+time.Duration(r.output)*t.token)
		var last time.Duration
		end := start + prefill
		for i := 0; i < r.output; i++ {
			end += t.token
			s.token(r, i, last, end, t)
			last = end
		}
	}
	return s.result(w, p)
}
