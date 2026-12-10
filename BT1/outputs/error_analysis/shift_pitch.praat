# TD-PSOLA diagnostic only. Render factors 0.8, 1.0 and 1.2 with the same duration.
form Pitch controls
    sentence Manifest
    sentence Destination
endform

paths = Read Strings from raw text file: manifest$
count = Get number of strings
for item from 1 to count
    selectObject: paths
    path$ = Get string: item
    snd = Read from file: path$
    duration = Get total duration
    for k from 0 to 2
        ratio = 0.8 + 0.2 * k
        selectObject: snd
        man = To Manipulation: 0.01, 60, 600
        tier = Extract pitch tier
        Multiply frequencies: 0, duration, ratio
        selectObject: man
        plusObject: tier
        Replace pitch tier
        selectObject: man
        rendered = Get resynthesis (overlap-add)
        Save as WAV file: destination$ + "/" + string$(item) + "_" + string$(k) + ".wav"
        removeObject: rendered
        removeObject: man
        removeObject: tier
    endfor
    removeObject: snd
endfor
