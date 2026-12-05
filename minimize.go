package main

import (
	"fmt"
	"time"
)

type simulation struct {
	timing
	cost     time.Duration
	prefetch bool
}

func (s simulation) run(w workload, policy string, gpus int) (result, error) {
	if policy == "dedicated" {
		if floor := dedicatedFloor(w.models); gpus < floor {
			return result{}, fmt.Errorf("dedicated needs at least %d GPUs", floor)
		}
	}
	p := newPool(gpus, w.models, s.cost, s.prefetch && policy == "per-token")
	switch policy {
	case "dedicated":
		return dedicated(w, p, s.timing), nil
	case "per-request":
		return perRequest(w, p, s.timing), nil
	case "per-token":
		return perToken(w, p, s.timing), nil
	}
	return result{}, fmt.Errorf("unknown policy %q", policy)
}

func (s simulation) minimize(w workload, policy string) (int, result, error) {
	low, limit := 1, 0
	target := w.tokens - w.tokens/100
	ideal := 0
	counts := make([]int, len(w.models))
	for _, r := range w.requests {
		counts[r.model]++
		last := r.at + s.prefill(r.prompt)
		for i := range r.output {
			end := last + s.token
			if end <= r.deadline(i, last, s.timing) {
				ideal++
			}
			last = end
		}
	}
	if ideal < target {
		return 0, result{}, fmt.Errorf("%s cannot meet 99%% on time", policy)
	}
	if policy == "dedicated" {
		low = dedicatedFloor(w.models)
	}
	for id, m := range w.models {
		count := counts[id]
		if policy == "dedicated" {
			count = max(1, count)
		}
		limit += count * m.gpus
	}
	tried := make(map[int]result)
	passes := func(gpus int) bool {
		r, ok := tried[gpus]
		if !ok {
			r, _ = s.run(w, policy, gpus)
			tried[gpus] = r
		}
		return r.onTime >= target
	}
	hi := low
	for hi < limit && !passes(hi) {
		hi = min(2*hi, limit)
	}
	if passes(hi) {
		left, right := low, hi
		for left < right {
			mid := left + (right-left)/2
			if passes(mid) {
				right = mid
			} else {
				left = mid + 1
			}
		}
		hi = left
	}
	for gpus := low; gpus <= hi; gpus++ {
		if passes(gpus) {
			return gpus, tried[gpus], nil
		}
	}
	return 0, result{}, fmt.Errorf("%s cannot meet 99%% on time", policy)
}
