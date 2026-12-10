# Called by analyze_six.py. Track vowel nuclei within the complete original WAV.
form Acoustic tracks
    sentence Manifest
    sentence Results
endform

writeFileLine: results$, "file", tab$, "measure", tab$, "setting", tab$, "time", tab$, "hz1", tab$, "hz2", tab$, "bw1", tab$, "bw2"
paths = Read Strings from raw text file: manifest$
count = Get number of strings
for item from 1 to count
    selectObject: paths
    path$ = Get string: item
    snd = Read from file: path$
    for k from 0 to 1
        floor = 60 + 30 * k
        selectObject: snd
        track = To Pitch: 0.005, floor, 600
        frames = Get number of frames
        for j from 1 to frames
            t = Get time from frame number: j
            f0 = Get value in frame: j, "Hertz"
            if f0 <> undefined
                appendFileLine: results$, item, tab$, "F0", tab$, floor, tab$, t, tab$, f0, tab$, "", tab$, "", tab$, ""
            endif
        endfor
        removeObject: track
    endfor
    for k from 0 to 3
        c = 4500 + 500 * k
        selectObject: snd
        track = To Formant (burg): 0.005, 5, c, 0.025, 50
        frames = Get number of frames
        for j from 1 to frames
            t = Get time from frame number: j
            f1 = Get value at time: 1, t, "Hertz", "Linear"
            f2 = Get value at time: 2, t, "Hertz", "Linear"
            b1 = Get bandwidth at time: 1, t, "Hertz", "Linear"
            b2 = Get bandwidth at time: 2, t, "Hertz", "Linear"
            if f1 <> undefined and f2 <> undefined and b1 <> undefined and b2 <> undefined
                appendFileLine: results$, item, tab$, "Burg", tab$, c, tab$, t, tab$, f1, tab$, f2, tab$, b1, tab$, b2
            endif
        endfor
        removeObject: track
    endfor
    removeObject: snd
endfor
