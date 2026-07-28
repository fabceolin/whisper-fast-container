{{- define "whisper-fast.jobName" -}}
{{- printf "%s-fast" .Release.Name | trunc 52 | trimSuffix "-" -}}
{{- end -}}
