[Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media, ContentType = WindowsRuntime] | Out-Null
$syn = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
$voice = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | Where-Object { $_.Language -like '*hi*' } | Select-Object -First 1
if ($voice) { $syn.Voice = $voice }
$stream = $syn.SynthesizeTextToStreamAsync('नमस्ते, आपके सामने मेज है।').GetAwaiter().GetResult()
$fileStream = [System.IO.File]::Create('test_hi_winrt.wav')
$stream.AsStreamForRead().CopyTo($fileStream)
$fileStream.Close()
Write-Output "WINRT_DONE"
