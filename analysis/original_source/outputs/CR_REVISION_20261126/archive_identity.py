"""Explicit archive schema; model suffixes are not inferred by segment count."""
import re
MODELS=('ridge10','ridge_cv6','ridge_exact')
def parse_archive(filename,tasks):
 stem=filename.removesuffix('.npz');match=re.fullmatch(r'f(\d+)_c(0\.25|0\.5|0\.75)_(.+)',stem)
 if not match:raise ValueError('Invalid archive prefix: '+filename)
 tail=match[3];hits=[m for m in MODELS if tail.endswith('_'+m)]
 if len(hits)!=1:raise ValueError('Invalid model suffix: '+filename)
 model=hits[0];task=tail[:-len(model)-1]
 if task not in tasks:raise ValueError('Unknown task: '+task)
 return int(match[1]),float(match[2]),task,model
