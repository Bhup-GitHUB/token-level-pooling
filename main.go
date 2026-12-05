package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"time"
)

func main() {
	if err := command(os.Args[1:]); err != nil && !errors.Is(err, flag.ErrHelp) {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func command(args []string) error {
	const usage = "usage: token-level-pooling <run|minimize|compare|sweep-switch|active> [flags]"
	if len(args) == 0 {
		return errors.New(usage)
	}
	name := args[0]
	switch name {
	case "-h", "--help", "help":
		fmt.Println(usage)
		return nil
	case "active":
		fs := flag.NewFlagSet(name, flag.ContinueOnError)
		models := fs.Int("models", 50, "number of models")
		rate := fs.Float64("lambda", 0.037, "arrivals per second per model")
		lifetime := fs.Duration("time", 16790*time.Millisecond, "request lifetime")
		window := fs.Duration("duration", time.Hour, "measurement window")
		seed := fs.Int64("seed", 1, "random seed")
		if err := parse(fs, args[1:]); err != nil {
			return err
		}
		if *models < 1 || !positive(*rate) || *lifetime <= 0 || *window <= 0 {
			return errors.New("models, lambda, time, and duration must be positive")
		}
		fmt.Printf("Active models  Expected %.2f  Simulated %.2f\n",
			expectedActive(*models, *rate, *lifetime), active(*models, *rate, *lifetime, *window, *seed))
		return nil
	case "run", "minimize", "compare", "sweep-switch":
	default:
		return fmt.Errorf("unknown command %q", name)
	}
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	count := fs.Int("models", 50, "number of models")
	rate := fs.Float64("lambda", 0.022, "mean arrivals per second per model")
	seed := fs.Int64("seed", 1, "random seed")
	duration := fs.Duration("duration", 3*time.Minute, "arrival window")
	prefill := fs.Float64("prefill-rate", 25000, "prompt tokens per second")
	decode := fs.Float64("decode-rate", 40, "output tokens per second")
	ttft := fs.Duration("ttft", 10*time.Second, "first token target")
	tbt := fs.Duration("tbt", 100*time.Millisecond, "time between tokens target")
	prefetch := fs.Bool("prefetch", false, "hide alternating resident model switches")
	switchMS := new(float64)
	if name != "sweep-switch" {
		switchMS = fs.Float64("switch_ms", 10, "milliseconds per model switch")
	}
	policy := new(string)
	gpus := new(int)
	if name == "run" || name == "minimize" {
		policy = fs.String("policy", "per-token", "dedicated, per-request, or per-token")
	}
	if name == "run" {
		gpus = fs.Int("gpus", 40, "number of GPUs")
	}
	if err := parse(fs, args[1:]); err != nil {
		return err
	}
	if *count < 1 || *duration <= 0 || !positive(*rate) {
		return errors.New("models, lambda, and duration must be positive")
	}
	if !positive(*prefill) || !positive(*decode) || *ttft <= 0 || *tbt <= 0 {
		return errors.New("rates and latency targets must be positive")
	}
	if *switchMS < 0 || math.IsNaN(*switchMS) || *switchMS >= float64(math.MaxInt64)/float64(time.Millisecond) {
		return errors.New("invalid switch_ms")
	}
	if name == "run" && *gpus < 1 {
		return errors.New("gpus must be positive")
	}
	if (name == "run" || name == "minimize") && *policy != "dedicated" && *policy != "per-request" && *policy != "per-token" {
		return fmt.Errorf("unknown policy %q", *policy)
	}
	token := float64(time.Second) / *decode
	if token > float64(math.MaxInt64)/1200 || float64(896*time.Second) / *prefill >= float64(math.MaxInt64) {
		return errors.New("token rates are too low")
	}
	w := generate(*count, *rate, *duration, *seed)
	if w.tokens == 0 {
		return errors.New("no requests in workload")
	}
	s := simulation{timing: timing{prefillRate: *prefill, token: max(1, time.Duration(token)), ttft: *ttft, tbt: *tbt},
		cost: time.Duration(*switchMS * float64(time.Millisecond)), prefetch: *prefetch}
	switch name {
	case "run":
		r, err := s.run(w, *policy, *gpus)
		if err != nil {
			return err
		}
		r.print()
	case "minimize":
		gpus, r, err := s.minimize(w, *policy)
		if err != nil {
			return err
		}
		fmt.Printf("GPUs needed: %d\n", gpus)
		r.print()
	case "compare":
		return compare(w, s)
	case "sweep-switch":
		return sweep(w, s)
	}
	return nil
}

func positive(n float64) bool {
	return n > 0 && !math.IsInf(n, 0)
}

func parse(fs *flag.FlagSet, args []string) error {
	fs.SetOutput(io.Discard)
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fs.SetOutput(os.Stdout)
			fs.Usage()
		}
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("unexpected argument %q", fs.Arg(0))
	}
	return nil
}
