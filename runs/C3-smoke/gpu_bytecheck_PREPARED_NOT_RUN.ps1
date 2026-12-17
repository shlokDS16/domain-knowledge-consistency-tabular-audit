# PREPARED, NOT RUN (Section 12.3 X3). Needs the owner's GPU approval and a free GPU (nvidia-smi: no other compute process > 2 GB).
# GPU byte-reproducibility check: the W3 TFM unit (w3a_k0: A1 TabPFN-3.5 on cuda, A2 grid PAVA, inner A2 pass) of a NON-C-3 main-study
# table (1480, ilpd) run twice from fresh run directories under runs/C3-smoke/; then the sealed checkpoint bytes are compared.
# Settings are the frozen study settings except one outer fold (the unit itself is unchanged).
$root = "C:\Users\Shlok\Downloads\research paper for proctor\Research paper proctor 4"
Set-Location -LiteralPath $root
$py = Join-Path $root ".venv-am17\Scripts\python.exe"
foreach ($rep in "gpu_rep1", "gpu_rep2") {
    & $py -I -W ignore analysis/revamp/c3/c3_unit_once.py --table 1480 --unit w3a_k0 --run-dir "runs/C3-smoke/$rep" --tfm-device cuda *>> "runs\C3-smoke\$rep.log"
}
& $py -I -c "import hashlib,pathlib,sys; r=pathlib.Path('runs/C3-smoke'); f=['ckpt/1480/w3a_k0.json','ckpt/1480/w3a_k0.npz']; h=[[hashlib.sha256((r/d/x).read_bytes()).hexdigest() for x in f] for d in ('gpu_rep1','gpu_rep2')]; print(h); sys.exit(0 if h[0]==h[1] else 1)" *>> "runs\C3-smoke\gpu_bytecheck.log"
