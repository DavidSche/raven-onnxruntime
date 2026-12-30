package vlm

import (
	"context"
	"errors"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/ort"
)

func TestRunWithOptionsContextPreCancelled(t *testing.T) {
	e := &Engine{}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	plainCalled := false
	optionsCalled := false
	err := e.runWithOptionsContext(ctx, "",
		func() error { plainCalled = true; return nil },
		func(*ort.RunOptions) error { optionsCalled = true; return nil },
	)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err=%v want context.Canceled", err)
	}
	if plainCalled || optionsCalled {
		t.Fatalf("run callbacks invoked for pre-cancelled context: plain=%v options=%v", plainCalled, optionsCalled)
	}
}

// nilContextForTest returns a nil context without passing the nil literal to a
// context-consuming helper, so the defensive nil normalization can be tested
// without tripping staticcheck SA1012.
func nilContextForTest() context.Context { return nil }

func TestRunWithOptionsContextNilUsesPlainPath(t *testing.T) {
	e := &Engine{}
	plainCalled := false
	optionsCalled := false
	err := e.runWithOptionsContext(nilContextForTest(), "",
		func() error { plainCalled = true; return nil },
		func(*ort.RunOptions) error { optionsCalled = true; return nil },
	)
	if err != nil {
		t.Fatalf("err=%v want nil", err)
	}
	if !plainCalled || optionsCalled {
		t.Fatalf("callbacks plain=%v options=%v want plain only", plainCalled, optionsCalled)
	}
	wantErr := errors.New("plain failure")
	err = e.runWithOptionsContext(context.Background(), "",
		func() error { return wantErr },
		func(*ort.RunOptions) error { return nil },
	)
	if !errors.Is(err, wantErr) {
		t.Fatalf("err=%v want %v", err, wantErr)
	}
}
