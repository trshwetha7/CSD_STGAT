x=[];
y_reg = [];
y_class = [];
myDir = uigetdir; %gets directory
myFiles = dir(fullfile(myDir,'*.mat')); %gets all wav files in struct
for k = 1:length(myFiles)
  baseFileName = myFiles(k).name;
  fullFileName = fullfile(myDir, baseFileName);
  fprintf(1, 'Now reading %s\n', fullFileName);
  load( fullFileName );
  EEG_GT = create_intermediate_labels(EEG_GT);
  x = [x, EEG_PW];
  y_class = [y_class, EEG_GT];
end

Data = [x;y_class];
csvwrite('ready_data/series.txt',Data)

function labels = create_intermediate_labels(labels)
    partition = 5;

    for i=1:size(labels,1) %Assuming every episode has only one CSD
        seg_len = sum(labels(i,:));
        if seg_len == 0
            continue
        end
        enter = ceil(seg_len/partition);
        leave = enter;
        stable = seg_len - leave - enter;
        seg = ones( 1, seg_len );
        seg(1:enter) = 2;
        seg(enter+stable:enter+stable+leave) = 3;
        labels(i,labels(i,:)>0) = seg;
    end
end