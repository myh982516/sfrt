# SFRT 2.5 G0 data download (hf-mirror). Resumable via curl -C -.
# 状态: 运行日志在 sfrt/logs/download.log；SHA 在下载完成后另行记录（data_spec.md）。
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$raw = Join-Path $root 'data\raw'
$log = Join-Path $root 'logs\download.log'
New-Item -ItemType Directory -Force -Path $raw, (Split-Path $log) | Out-Null

$items = @(
  @{p='fineweb\000_00000.parquet';  u='https://hf-mirror.com/datasets/HuggingFaceFW/fineweb/resolve/main/sample/10BT/000_00000.parquet'},
  @{p='wikitext\train-00000-of-00002.parquet'; u='https://hf-mirror.com/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/train-00000-of-00002.parquet'},
  @{p='wikitext\train-00001-of-00002.parquet'; u='https://hf-mirror.com/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/train-00001-of-00002.parquet'},
  @{p='wikitext\validation-00000-of-00001.parquet'; u='https://hf-mirror.com/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/validation-00000-of-00001.parquet'},
  @{p='wikitext\test-00000-of-00001.parquet'; u='https://hf-mirror.com/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/test-00000-of-00001.parquet'},
  @{p='code_ood\codeparrot-clean-valid.json.gz'; u='https://hf-mirror.com/datasets/codeparrot/codeparrot-clean-valid/resolve/main/file-000000000054.json.gz'},
  @{p='instruct\alpaca.parquet'; u='https://hf-mirror.com/datasets/tatsu-lab/alpaca/resolve/main/data/train-00000-of-00001-a09b74b3ef9c3b56.parquet'},
  @{p='instruct\dolly-15k.jsonl'; u='https://hf-mirror.com/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl'},
  @{p='instruct\oasst1_ready.jsonl.gz'; u='https://hf-mirror.com/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_ready.messages.jsonl.gz'}
)

foreach ($it in $items) {
  $dst = Join-Path $raw $it.p
  New-Item -ItemType Directory -Force -Path (Split-Path $dst) | Out-Null
  if (Test-Path $dst) {
    Add-Content -Path $log -Value ("[{0}] skip (exists): {1} ({2} bytes)" -f (Get-Date -Format s), $it.p, (Get-Item $dst).Length)
    continue
  }
  Add-Content -Path $log -Value ("[{0}] start: {1}" -f (Get-Date -Format s), $it.p)
  & curl.exe -L --fail --retry 8 --retry-delay 4 --retry-all-errors -C - --max-time 0 -o $dst $it.u 2>&1 |
    Out-File -Append -Encoding utf8 $log
  $code = $LASTEXITCODE
  $size = if (Test-Path $dst) { (Get-Item $dst).Length } else { 0 }
  Add-Content -Path $log -Value ("[{0}] done: {1} exit={2} size={3}" -f (Get-Date -Format s), $it.p, $code, $size)
  if ($code -ne 0) { throw "download failed: $($it.p) exit=$code" }
}
Add-Content -Path $log -Value ("[{0}] ALL DONE" -f (Get-Date -Format s))
