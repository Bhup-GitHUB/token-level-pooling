package main

import (
	"cmp"
	"math"
	"math/rand"
	"slices"
	"time"
)

type model struct {
	gpus   int
	weight float64
}

type request struct {
	at     time.Duration
	model  int
	prompt int
	output int
}

type workload struct {
	models   []model
	requests []request
	duration time.Duration
	tokens   int
}

func generate(models int, rate float64, duration time.Duration, seed int64) workload {
	rng := rand.New(rand.NewSource(seed))
	w := workload{models: make([]model, models), duration: duration}
	var total float64
	for i := range w.models {
		m := model{gpus: 1, weight: math.Pow(float64(i+1), -1.1)}
		if i%5 == 1 {
			m.gpus = 4
		}
		w.models[i] = m
		total += m.weight
	}
	const window = 30 * time.Second
	for id, m := range w.models {
		baseRate := rate * float64(models) * m.weight / total
		for start := time.Duration(0); start < duration; start += window {
			windowRate := baseRate * 0.7
			if rng.Intn(5) == 0 {
				windowRate = baseRate * 2.2
			}
			end := min(start+window, duration)
			for at := start; ; {
				gap := rng.ExpFloat64() / windowRate * float64(time.Second)
				if gap >= float64(end-at) {
					break
				}
				at += max(1, time.Duration(gap))
				r := request{at: at, model: id, prompt: 128 + rng.Intn(769), output: 160 + rng.Intn(1041)}
				w.requests = append(w.requests, r)
				w.tokens += r.output
			}
		}
	}
	slices.SortStableFunc(w.requests, func(a, b request) int { return cmp.Compare(a.at, b.at) })
	return w
}
