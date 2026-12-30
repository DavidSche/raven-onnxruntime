// Package modelutil centralizes small geometry, mask, and ONNX input-layout
// helpers shared by the vision model packages. It only depends on the Go
// standard library and vision/internal/onnxmeta so every model package can
// import it without creating dependency cycles.
package modelutil

// SquareImageParams records the original image dimensions of a square-resized
// model input. Square-input vision model packages alias their local
// imageParams type to this shared record so post-processing uses one geometry
// contract.
type SquareImageParams struct {
	OrigW, OrigH int
}

// LetterboxImageParams records the original image dimensions and the
// letterbox transform used to fit the image into a square model input. YOLO
// packages alias their local imageParams type to this shared record so all
// post-processing and mask projection share one geometry contract.
type LetterboxImageParams struct {
	OrigW, OrigH int
	Scale        float32
	PadX, PadY   int
}

// DepthImageParams records the original image dimensions and the resized
// model-input dimensions chosen by the aspect-preserving upper-bound resize
// used by Depth-Anything-3.
type DepthImageParams struct {
	OrigW, OrigH int
	NewW, NewH   int
}
