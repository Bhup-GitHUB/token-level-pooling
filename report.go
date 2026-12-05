package main

import (
	"encoding/csv"
	"fmt"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"text/tabwriter"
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

func (r result) print() {
	fmt.Printf("Tokens on time: %.2f%% (%d/%d)\n", r.rate()*100, r.onTime, r.tokens)
	fmt.Printf("TTFT p50: %s\nTTFT p99: %s\nTime between tokens p99: %s\n", latency(r.ttft50), latency(r.ttft99), latency(r.tbt99))
	fmt.Printf("GPU utilization: %.2f%%\nModels per GPU: %.2f\nSwitches: %d\n", r.utilization*100, r.modelsPerGPU, r.switches)
}

func latency(d time.Duration) string {
	if d == 0 {
		return "-"
	}
	return d.Round(time.Microsecond).String()
}

func compare(w workload, s simulation) error {
	rows := [][]string{{"Policy", "GPUs", "Models/GPU", "Utilization", "p99 TTFT", "Saving vs dedicated"}}
	records := [][]string{{"policy", "gpus", "models_per_gpu", "utilization_pct", "p99_ttft_ms", "saving_pct"}}
	baseline := 0
	for _, policy := range []string{"dedicated", "per-request", "per-token"} {
		gpus, r, err := s.minimize(w, policy)
		if err != nil {
			return err
		}
		if baseline == 0 {
			baseline = gpus
		}
		saving := 100 * float64(baseline-gpus) / float64(baseline)
		count := strconv.Itoa(gpus)
		models := fmt.Sprintf("%.2f", r.modelsPerGPU)
		util := fmt.Sprintf("%.2f", r.utilization*100)
		gain := fmt.Sprintf("%.2f", saving)
		rows = append(rows, []string{policy, count, models, util + "%", latency(r.ttft99), gain + "%"})
		records = append(records, []string{policy, count, models, util, fmt.Sprintf("%.3f", float64(r.ttft99)/float64(time.Millisecond)), gain})
	}
	return writeTable("compare.csv", rows, records)
}

func sweep(w workload, s simulation) error {
	rows := [][]string{{"Switch (ms)", "GPUs"}}
	for _, ms := range []int{10, 25, 50, 100, 250, 500, 1000, 3000, 10000, 30000} {
		s.cost = time.Duration(ms) * time.Millisecond
		gpus, _, err := s.minimize(w, "per-token")
		if err != nil {
			return err
		}
		rows = append(rows, []string{strconv.Itoa(ms), strconv.Itoa(gpus)})
	}
	records := append([][]string{{"switch_ms", "gpus"}}, rows[1:]...)
	return writeTable("switch.csv", rows, records)
}

func writeTable(path string, rows, records [][]string) error {
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	err = csv.NewWriter(file).WriteAll(records)
	if closeErr := file.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		return err
	}
	table := tabwriter.NewWriter(os.Stdout, 0, 4, 2, ' ', 0)
	for _, row := range rows {
		fmt.Fprintln(table, strings.Join(row, "\t"))
	}
	return table.Flush()
}
