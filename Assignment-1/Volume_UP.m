
[y, Fs] = audioread("song_data\Actor_01\03-01-08-01-01-01-01.wav");

y_boosted = y * 10; 

sound(y_boosted, Fs);

[y, Fs] = audiowrite("song_data\Actor_01\03-01-08-01-01-01-01_mod.wav");