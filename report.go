package main

import (
	"math"
	"slices"
	"time"
)

type result struct {
	onTime       int
	tokens       int
	ttft50       time.Duration
	ttft99       time.Duration
	tbt99        time.Duration
	utilization  float64
	modelsPerGPU float64
	switches     int
}

type tally struct {
	onTime int
	first  []time.Duration
	gaps   map[time.Duration]int
	steps  int
}

func (s *tally) token(r request, index int, last, end time.Duration, t timing) {
	deadline := r.at + t.ttft + time.Duration(index)*t.tbt
	if index == 0 {
		s.first = append(s.first, end-r.at)
	} else {
		if s.gaps == nil {
			s.gaps = make(map[time.Duration]int)
		}
		s.gaps[end-last]++
		s.steps++
		deadline = min(deadline, last+t.tbt)
	}
	if end <= deadline {
		s.onTime++
	}
}

func (s *tally) result(w workload, p *pool) result {
	r := result{onTime: s.onTime, tokens: w.tokens, switches: p.switches}
	if len(s.first) > 0 {
		slices.Sort(s.first)
		r.ttft50 = s.first[(len(s.first)-1)/2]
		r.ttft99 = s.first[len(s.first)-len(s.first)/100-1]
	}
	gaps := make([]time.Duration, 0, len(s.gaps))
	for gap := range s.gaps {
		gaps = append(gaps, gap)
	}
	slices.Sort(gaps)
	rank := s.steps - s.steps/100
	for _, gap := range gaps {
		rank -= s.gaps[gap]
		if rank <= 0 {
			r.tbt99 = gap
			break
		}
	}
	end := w.duration
	var busy float64
	for _, g := range p.gpus {
		end = max(end, g.free)
		busy += float64(g.busy)
		r.modelsPerGPU += float64(g.peak)
	}
	r.modelsPerGPU /= float64(len(p.gpus))
	if end > 0 {
		r.utilization = busy / (float64(end) * float64(len(p.gpus)))
	}
	return r
}

func (r result) rate() float64 {
	if r.tokens == 0 {
		return math.NaN()
	}
	return float64(r.onTime) / float64(r.tokens)
}
