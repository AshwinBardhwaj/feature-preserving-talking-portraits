"""Run MFA with a narrow Windows quoted-executable compatibility fix.

MFA 3.4.3 thirdparty_binary returns an already quoted path when it contains
spaces. Passing that string as argv[0] to subprocess on Windows double-quotes
it and raises WinError 5. Strip only surrounding quotes from a verified existing
executable in a non-shell argument list. Shell command strings are untouched.
"""
import os
from pathlib import Path
import runpy
import subprocess

OriginalPopen=subprocess.Popen


class WindowsPopen(OriginalPopen):
    def __init__(self,args,*positional,**kwargs):
        if os.name=="nt" and isinstance(args,(list,tuple)) and args and not kwargs.get("shell",False):
            first=args[0]
            if isinstance(first,str) and first.startswith('"') and first.endswith('"') and Path(first[1:-1]).is_file():
                args=[first[1:-1],*args[1:]]
        super().__init__(args,*positional,**kwargs)


if __name__=="__main__":
    subprocess.Popen=WindowsPopen
    runpy.run_module("montreal_forced_aligner",run_name="__main__")
