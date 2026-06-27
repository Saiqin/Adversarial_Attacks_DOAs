function [Mean_X, Max_X,Min_X] = Cons(fai_SVML,fai_APML ,fai_SumDiff,fai_SS,fai_DBF,fai_music,pred_doa_deg,DOAs)

X = (fai_SVML-DOAs).^2;
Mean_SVML= squeeze(sqrt(mean(  X  ,[1 3]  )));
Max_SVML = sqrt(max(X,[],[1 3]));
Min_SVML = sqrt(min(X,[],[1 3]));

X = (fai_APML-DOAs).^2;
Mean_APML = squeeze(sqrt(mean(  X  ,[1 3]  )));
Max_APML = sqrt(max(X,[],[1 3]));
Min_APML = sqrt(min(X,[],[1 3]));

X = (fai_SumDiff-DOAs).^2;
Mean_SumDiff = squeeze(sqrt(mean(  X  ,[1 3]  )));
Max_SumDiff = sqrt(max(X,[],[1 3]));
Min_SumDiff = sqrt(min(X,[],[1 3]));

X = (fai_SS-DOAs).^2;
Mean_SS = squeeze(sqrt(mean(  X  ,[1 3]  )));
Max_SS = sqrt(max(X,[],[1 3]));
Min_SS = sqrt(min(X,[],[1 3]));

X = (fai_DBF-DOAs).^2;
Mean_DBF = squeeze(sqrt(mean(  X  ,[1 3]  )));
Max_DBF = sqrt(max(X,[],[1 3]));
Min_DBF = sqrt(min(X,[],[1 3]));

X = (fai_music-DOAs).^2;
Mean_music = squeeze(sqrt(mean(  X  ,[1 3]  )));
Max_music = sqrt(max(X,[],[1 3]));
Min_music = sqrt(min(X,[],[1 3]));

X = (pred_doa_deg-DOAs).^2;
Mean_pred_doa = squeeze(sqrt(mean(  X  ,[1 3]  )));
Max_pred_doa = sqrt(max(X,[],[1 3]));
Min_pred_doa = sqrt(min(X,[],[1 3]));

Mean_X = [Mean_APML;Mean_SumDiff;Mean_SS;Mean_DBF;Mean_music;Mean_pred_doa;Mean_SVML];
Max_X = [Max_APML;Max_SumDiff;Max_SS;Max_DBF;Max_music;Max_pred_doa;Max_SVML];
Min_X = [Min_APML;Min_SumDiff;Min_SS;Min_DBF;Min_music;Min_pred_doa;Min_SVML];