package main

import (
	"math"
	"testing"
	"time"
)

func TestActive(t *testing.T) {
	for _, tc := range []struct {
		name string
		rate float64
		want float64
	}{
		{"paper example", 0.037, 46},
		{"no arrivals", 0, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const lifetime = 16790 * time.Millisecond
			expected := expectedActive(100, tc.rate, lifetime)
			simulated := active(100, tc.rate, lifetime, time.Hour, 1)
			if math.Abs(expected-tc.want) > 0.5 || math.Abs(simulated-expected) > 1 {
				t.Fatalf("expected %.2f, simulated %.2f, want about %.2f", expected, simulated, tc.want)
			}
		})
	}
}

func TestPoolSizes(t *testing.T) {
	w := generate(50, 0.022, 3*time.Minute, 1)
	for _, tc := range []struct {
		name    string
		policy  string
		cost    time.Duration
		atLeast bool
	}{
		{"free switching", "per-token", 0, false},
		{"dedicated groups", "dedicated", 10 * time.Millisecond, true},
		{"slow switching", "per-token", 30 * time.Second, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := simulation{timing: timing{prefillRate: 25000, token: 25 * time.Millisecond,
				ttft: 10 * time.Second, tbt: 100 * time.Millisecond}, cost: tc.cost}
			ref := 40 + 10*4
			if tc.policy == "dedicated" {
				if _, err := s.run(w, tc.policy, ref-1); err == nil {
					t.Fatal("accepted fewer GPUs than the dedicated groups need")
				}
			} else {
				var err error
				ref, _, err = s.minimize(w, "per-request")
				if err != nil {
					t.Fatal(err)
				}
			}
			got, r, err := s.minimize(w, tc.policy)
			if err != nil {
				t.Fatal(err)
			}
			if r.rate() < 0.99 || tc.atLeast && got < ref || !tc.atLeast && got > ref {
				t.Fatalf("%s needed %d GPUs at %.2f%% on time, reference %d GPUs", tc.policy, got, 100*r.rate(), ref)
			}
		})
	}
}
