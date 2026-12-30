package groundedsam2

import "testing"

func TestSegEngineDestroyNilSafe(t *testing.T) {
	var nilEng *SegEngine
	nilEng.Destroy()
	empty := &SegEngine{}
	empty.Destroy()
	empty.Destroy()
}
