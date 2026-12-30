package imageproc

import (
	"fmt"
	"image"
	"image/color"
)

// RGBImage is a tightly packed 8-bit RGB image (row-major, 3 bytes/pixel).
type RGBImage struct {
	Width  int
	Height int
	Pix    []byte
}

// NewRGBImage allocates an RGB image.
func NewRGBImage(width, height int) (*RGBImage, error) {
	if width <= 0 || height <= 0 {
		return nil, fmt.Errorf("imageproc: invalid image dimensions %dx%d", width, height)
	}
	if int64(width)*int64(height) > int64(int(^uint(0)>>1))/3 {
		return nil, fmt.Errorf("imageproc: image dimensions %dx%d overflow allocation", width, height)
	}
	return &RGBImage{Width: width, Height: height, Pix: make([]byte, width*height*3)}, nil
}

// Clone returns a deep copy.
func (im *RGBImage) Clone() *RGBImage {
	if im == nil {
		return nil
	}
	out := &RGBImage{Width: im.Width, Height: im.Height, Pix: make([]byte, len(im.Pix))}
	copy(out.Pix, im.Pix)
	return out
}

// At returns R,G,B at (x,y).
func (im *RGBImage) At(x, y int) (uint8, uint8, uint8) {
	i := (y*im.Width + x) * 3
	return im.Pix[i], im.Pix[i+1], im.Pix[i+2]
}

// ToRGB converts an image.Image to RGB by dropping alpha (Pillow
// Image.convert("RGB") semantics) and without color-space conversion.
func ToRGB(img image.Image) (*RGBImage, error) {
	if img == nil {
		return nil, fmt.Errorf("imageproc: nil image")
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if w <= 0 || h <= 0 {
		return nil, fmt.Errorf("imageproc: empty image bounds %v", b)
	}
	out, err := NewRGBImage(w, h)
	if err != nil {
		return nil, err
	}
	switch src := img.(type) {
	case *image.NRGBA:
		for y := 0; y < h; y++ {
			row := src.Pix[(y+b.Min.Y-src.Rect.Min.Y)*src.Stride+(b.Min.X-src.Rect.Min.X)*4:]
			dst := out.Pix[y*w*3:]
			for x := 0; x < w; x++ {
				dst[x*3] = row[x*4]
				dst[x*3+1] = row[x*4+1]
				dst[x*3+2] = row[x*4+2]
			}
		}
		return out, nil
	case *image.RGBA:
		// RGBA is alpha-premultiplied. For opaque images (the normal case for
		// PNG/JPEG RGB fixtures) channels are direct; otherwise unpremultiply.
		for y := 0; y < h; y++ {
			row := src.Pix[(y+b.Min.Y-src.Rect.Min.Y)*src.Stride+(b.Min.X-src.Rect.Min.X)*4:]
			dst := out.Pix[y*w*3:]
			for x := 0; x < w; x++ {
				switch a := row[x*4+3]; a {
				case 255:
					dst[x*3] = row[x*4]
					dst[x*3+1] = row[x*4+1]
					dst[x*3+2] = row[x*4+2]
				case 0:
					dst[x*3], dst[x*3+1], dst[x*3+2] = 0, 0, 0
				default:
					c := color.NRGBAModel.Convert(src.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA)
					dst[x*3], dst[x*3+1], dst[x*3+2] = c.R, c.G, c.B
				}
			}
		}
		return out, nil
	case *image.Gray:
		for y := 0; y < h; y++ {
			row := src.Pix[(y+b.Min.Y-src.Rect.Min.Y)*src.Stride+(b.Min.X-src.Rect.Min.X):]
			dst := out.Pix[y*w*3:]
			for x := 0; x < w; x++ {
				v := row[x]
				dst[x*3], dst[x*3+1], dst[x*3+2] = v, v, v
			}
		}
		return out, nil
	default:
		for y := 0; y < h; y++ {
			dst := out.Pix[y*w*3:]
			for x := 0; x < w; x++ {
				c := color.NRGBAModel.Convert(img.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA)
				dst[x*3], dst[x*3+1], dst[x*3+2] = c.R, c.G, c.B
			}
		}
		return out, nil
	}
}
