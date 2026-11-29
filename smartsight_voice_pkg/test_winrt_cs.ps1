
 = @'
using System;
using System.IO;
using System.Runtime.InteropServices.WindowsRuntime;
using Windows.Media.SpeechSynthesis;

public class WinRTSpeaker {
    public static void Speak(string text, string lang, string outWav) {
        var synth = new SpeechSynthesizer();
        foreach (var v in SpeechSynthesizer.AllVoices) {
            if (v.Language.ToLower().Contains(lang.ToLower())) {
                synth.Voice = v;
                break;
            }
        }
        var op = synth.SynthesizeTextToStreamAsync(text);
        while (op.Status == Windows.Foundation.AsyncStatus.Started) {
            System.Threading.Thread.Sleep(10);
        }
        var stream = op.GetResults();
        var streamBytes = new byte[stream.Size];
        var buf = WindowsRuntimeBufferExtensions.AsBuffer(streamBytes);
        var readOp = stream.ReadAsync(buf, (uint)stream.Size, Windows.Storage.Streams.InputStreamOptions.None);
        while (readOp.Status == Windows.Foundation.AsyncStatus.Started) {
            System.Threading.Thread.Sleep(10);
        }
        File.WriteAllBytes(outWav, streamBytes);
    }
}
'@
Add-Type -TypeDefinition  -Language CSharp
[WinRTSpeaker]::Speak('नमस्ते आपके सामने मेज है', 'hi', 'winrt_hi_test.wav')
