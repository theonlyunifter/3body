$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$source = [System.IO.File]::ReadAllText((Join-Path $root '3bd.cpp'))
$window = [System.IO.File]::ReadAllText((Join-Path $root 'tests\_preview_window.inc'))
$marker = 'int main(int argc, char** argv) {'
$source = $source.Replace($marker, $window + "`n" + $marker)
$old = '    sf::RenderWindow window(sf::VideoMode(WIN_W, WIN_H),'
if (-not $source.Contains($old)) { throw 'window ctor not found' }
$source = $source.Replace($old, '    PreviewWindow window(sf::VideoMode(WIN_W, WIN_H),')
$dir = Join-Path $env:TEMP '3body-preview-v6'
[System.IO.Directory]::CreateDirectory($dir) | Out-Null
$out = Join-Path $dir 'preview.cpp'
[System.IO.File]::WriteAllText($out, $source, (New-Object System.Text.UTF8Encoding($false)))
$exe = Join-Path $dir 'preview.exe'
$compiler = (Select-String -Path build.bat -Pattern 'TDM-GCC' | Select-Object -First 1).Line.Split('"')[1].Substring(4)
& $compiler -std=c++14 -O2 -finput-charset=UTF-8 -I"$root" -I"$root\include" '-IC:\SFML-My\include' $out -o $exe '-LC:\SFML-My\lib' -lsfml-graphics -lsfml-window -lsfml-system
if ($LASTEXITCODE -ne 0) { throw 'preview compile failed' }
$env:PATH = "$root;$env:PATH"
$frames = Join-Path $dir 'frames'
$gpp = 'D:\LenovoSoftstore\Install\embarcadero dev c++\Dev-Cpp?'
