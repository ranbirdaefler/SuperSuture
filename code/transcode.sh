#!/bin/bash
for v in C42I B61D A88O B68G C46R; do
  ffmpeg -y -loglevel error -i ../../pool/aix_$v.mp4 -an -vf "scale=960:540,fps=15" -c:v libx264 -preset veryfast -crf 28 -pix_fmt yuv420p -movflags +faststart clips/aix_$v.mp4 && echo "done $v"
done
echo ALLDONE
