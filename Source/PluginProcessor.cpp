#include "PluginProcessor.h"
#include "PluginEditor.h"

VocalCrunchProcessor::VocalCrunchProcessor()
    : AudioProcessor (BusesProperties()
                        .withInput  ("Input",  juce::AudioChannelSet::stereo(), true)
                        .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
      apvts (*this, nullptr, "PARAMS", createLayout())
{
    amountParam = apvts.getRawParameterValue ("amount");
    bypassParam = apvts.getRawParameterValue ("bypass");
    iphoneParam = apvts.getRawParameterValue ("iphone");
    formats.registerBasicFormats();
}

juce::AudioProcessorValueTreeState::ParameterLayout VocalCrunchProcessor::createLayout()
{
    juce::AudioProcessorValueTreeState::ParameterLayout l;
    l.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { "amount", 1 }, "Amount",
                                                        juce::NormalisableRange<float> (0.0f, 100.0f, 0.1f), 50.0f,
                                                        juce::AudioParameterFloatAttributes().withLabel ("%")));
    l.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { "iphone", 1 }, "iPhone",
                                                        juce::NormalisableRange<float> (0.0f, 100.0f, 0.1f), 0.0f,
                                                        juce::AudioParameterFloatAttributes().withLabel ("%")));
    l.add (std::make_unique<juce::AudioParameterBool> (juce::ParameterID { "bypass", 1 }, "A/B (dry)", false));
    return l;
}

bool VocalCrunchProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    auto out = layouts.getMainOutputChannelSet();
    if (out != juce::AudioChannelSet::mono() && out != juce::AudioChannelSet::stereo()) return false;
    return layouts.getMainInputChannelSet() == out || layouts.getMainInputChannelSet().isDisabled();
}

void VocalCrunchProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    deviceRate = sampleRate;
    dsp.prepare (sampleRate, juce::jmax (64, samplesPerBlock));
    setLatencySamples (dsp.latency());
}

void VocalCrunchProcessor::processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;
    const int n = buffer.getNumSamples();
    const int nch = buffer.getNumChannels();
    for (int c = getTotalNumInputChannels(); c < nch; ++c) buffer.clear (c, 0, n);

    // test player replaces live input while playing
    if (playing.load() && fileLoaded.load())
    {
        const juce::SpinLock::ScopedTryLockType lock (playerLock);
        if (lock.isLocked() && fileBuf.getNumSamples() > 1)
        {
            const double step = fileRate / deviceRate;
            const int len = fileBuf.getNumSamples();
            const int fch = fileBuf.getNumChannels();
            for (int i = 0; i < n; ++i)
            {
                int i0 = (int) playPos; float fr = (float) (playPos - i0);
                int i1 = (i0 + 1) % len;
                for (int c = 0; c < nch; ++c)
                {
                    const float* src = fileBuf.getReadPointer (juce::jmin (c, fch - 1));
                    buffer.setSample (c, i, src[i0] + fr * (src[i1] - src[i0]));
                }
                playPos += step;
                if (playPos >= len) playPos -= len;
            }
        }
    }

    dsp.setMain (amountParam->load() / 100.0f);
    dsp.setIPhone (iphoneParam->load() / 100.0f);
    dsp.setBypass (bypassParam->load() > 0.5f);
    float* L = buffer.getWritePointer (0);
    float* R = nch > 1 ? buffer.getWritePointer (1) : nullptr;
    dsp.process (L, R, n);

    mIn.store (dsp.meterIn); mOut.store (dsp.meterOut);
    mStab.store (dsp.meterStab); mRider.store (dsp.meterRider); mComp.store (dsp.meterComp);
}

bool VocalCrunchProcessor::loadFile (const juce::File& f)
{
    std::unique_ptr<juce::AudioFormatReader> reader (formats.createReaderFor (f));
    if (reader == nullptr) return false;
    const auto maxLen = (juce::int64) (reader->sampleRate * 600); // cap 10 min
    const int len = (int) juce::jmin (reader->lengthInSamples, maxLen);
    juce::AudioBuffer<float> tmp ((int) juce::jmax (1u, juce::jmin (2u, reader->numChannels)), len);
    reader->read (&tmp, 0, len, 0, true, true);
    {
        const juce::SpinLock::ScopedLockType lock (playerLock);
        fileBuf = std::move (tmp);
        fileRate = reader->sampleRate;
        playPos = 0;
    }
    loadedName = f.getFileName();
    fileLoaded.store (true);
    return true;
}

void VocalCrunchProcessor::getStateInformation (juce::MemoryBlock& dest)
{
    if (auto xml = apvts.copyState().createXml()) copyXmlToBinary (*xml, dest);
}

void VocalCrunchProcessor::setStateInformation (const void* data, int size)
{
    if (auto xml = getXmlFromBinary (data, size))
        if (xml->hasTagName (apvts.state.getType())) apvts.replaceState (juce::ValueTree::fromXml (*xml));
}

juce::AudioProcessorEditor* VocalCrunchProcessor::createEditor() { return new VocalCrunchEditor (*this); }

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new VocalCrunchProcessor(); }
