package groundingdino

import "testing"

func TestDetEngineDestroyNilSafe(t *testing.T) {
	var nilEng *DetEngine
	nilEng.Destroy()
	empty := &DetEngine{}
	empty.Destroy()
	empty.Destroy()
}
