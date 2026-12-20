Add-Type -AssemblyName System.Drawing

$out = Join-Path $PSScriptRoot 'grpo-gsm8k-linkedin.png'
$bmp = New-Object System.Drawing.Bitmap(1200, 1200)
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
$g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit

function Brush($hex) { New-Object System.Drawing.SolidBrush([System.Drawing.ColorTranslator]::FromHtml($hex)) }
function Font($size, $style = [System.Drawing.FontStyle]::Regular) { New-Object System.Drawing.Font('Arial', $size, $style) }
function Label($s, $font, $brush, $x, $y) { $g.DrawString($s, $font, $brush, [float]$x, [float]$y) }

$bg = Brush '#0B1220'; $white = Brush '#F7FAFC'; $muted = Brush '#B2C1D1'
$blue = Brush '#57A6FF'; $teal = Brush '#39D5C7'; $gray = Brush '#64748B'; $low = Brush '#C6818D'
$grid = Brush '#233247'; $panel = Brush '#111D2E'
$g.FillRectangle($bg, 0, 0, 1200, 1200)
$g.FillRectangle($panel, 70, 275, 1060, 725)

Label 'MY GSM8K EXPERIMENT' (Font 19 ([System.Drawing.FontStyle]::Bold)) $teal 72 66
Label 'What improved a 0.5B model?' (Font 47 ([System.Drawing.FontStyle]::Bold)) $white 68 112
Label 'Qwen2.5-0.5B-Instruct  |  Full test split: 1,319 questions' (Font 22) $muted 72 204

$names = @('Starting model','SFT (LoRA)','GRPO','Dr. GRPO @ 200')
$values = @(42.08,32.30,45.03,46.02)
$brushes = @($gray,$low,$blue,$teal)
$top = 332; $gap = 153; $barX = 142; $barMax = 850
for ($i=0; $i -lt 4; $i++) {
  $y = $top + $i*$gap
  Label $names[$i] (Font 24 ([System.Drawing.FontStyle]::Bold)) $white $barX $y
  $g.FillRectangle($grid, $barX, ($y+49), $barMax, 42)
  $w = [int]($barMax * $values[$i] / 50)
  $g.FillRectangle($brushes[$i], $barX, ($y+49), $w, 42)
  Label ($values[$i].ToString('0.00') + '%') (Font 25 ([System.Drawing.FontStyle]::Bold)) $white 1003 ($y+48)
}

Label '+3.94 percentage points vs. start' (Font 27 ([System.Drawing.FontStyle]::Bold)) $teal 142 938
Label 'Exact numeric-answer accuracy  |  Greedy decoding' (Font 19) $muted 72 1054
Label 'Best observed checkpoint; Dr. GRPO fell to 44.66% at step 250.' (Font 19) $muted 72 1090

$bmp.Save($out, [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose(); $bmp.Dispose()
Write-Output $out
