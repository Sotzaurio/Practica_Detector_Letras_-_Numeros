% ============================================================
% Reconocimiento de letras (A–Z) por similitud de formas
% Uso:
%   - Poner este script en la carpeta del proyecto
%   - Tener la carpeta 'Letras_y_numeros' con imágenes de A..Z
%   - Colocar 'LetraT.jpeg' (o la que quieras) en la misma carpeta
%   - Ejecutar: clasificar_letra
% ============================================================

clc; clear; close all;

% -------- Parámetros --------
dir_referencias   = fullfile(pwd, 'Letras_y_numeros'); % carpeta con A..Z
archivo_busqueda  = fullfile(pwd, 'LetraT.jpeg');      % imagen a clasificar
tamanho_normal    = [64 64];                           % tamaño común

% -------- Preprocesar la imagen de entrada --------
I_in   = imread(archivo_busqueda);
maskIn = extraer_mascara_letra(I_in);
roiIn  = normalizar_roi(maskIn, tamanho_normal); % 64x64 lógico

% -------- Cargar y preprocesar referencias --------
[labels, refs] = cargar_referencias(dir_referencias, tamanho_normal);
% refs: cell array de máscaras lógicas 64x64

% -------- Puntuar similitudes --------
n = numel(refs);
scores = zeros(n,3); % [cos, dice, ncc]
for i = 1:n
    A = roiIn;
    B = refs{i};

    % Vectorizar
    a = A(:); b = B(:);

    % Similitud coseno (convertir a double por norm)
    cosSim = dot(double(a), double(b)) / (norm(double(a))*norm(double(b)) + eps);

    % DICE (sobre máscaras)
    inter = sum(a & b);
    dice  = 2*inter / (sum(a) + sum(b) + eps);

    % Correlación 2D normalizada (NCC) a tamaño fijo (double centrado)
    Ad = double(A) - mean(A(:));
    Bd = double(B) - mean(B(:));
    ncc = sum(Ad(:).*Bd(:)) / (norm(Ad(:))*norm(Bd(:)) + eps);

    scores(i,:) = [cosSim, dice, ncc];
end

% Combinar métricas (ajusta pesos si quieres)
w = [0.45, 0.35, 0.20];              % pesos: cos, dice, ncc
score_total = scores*w(:);

% -------- Elegir mejor --------
[score_orden, idx_orden] = sort(score_total, 'descend');
idx_mejor   = idx_orden(1);
mejor_letra = labels(idx_mejor);
mejor_score = score_orden(1);

fprintf('\n--- RESULTADO ---\n');
fprintf('Caracter reconocido: %s | Puntaje = %.4f\n', mejor_letra, mejor_score);

% -------- Mostrar solo original y mejor coincidencia --------
figure('Name','Resultado','NumberTitle','off');
tiledlayout(1,2, 'Padding','compact','TileSpacing','compact');

% Imagen original
nexttile; imshow(I_in); title('Imagen original');

% Mejor coincidencia
nexttile; imshow(refs{idx_mejor});
ttl = sprintf('Reconocida: %s | Puntaje=%.3f\n(cos=%.3f, dice=%.3f, ncc=%.3f)', ...
    labels(idx_mejor), score_total(idx_mejor), ...
    scores(idx_mejor,1), scores(idx_mejor,2), scores(idx_mejor,3));
title(ttl, 'Interpreter','none', 'FontSize',9);

% ============================================================
% ----------------------- FUNCIONES --------------------------
% ============================================================

function mask = extraer_mascara_letra(I)
    % Convierte a gris, equaliza, binariza, invierte si hace falta,
    % limpia ruido, rellena, toma el componente principal y deskew.

    if size(I,3) > 1
        G = rgb2gray(I);
    else
        G = I;
    end
    G = im2uint8(G);

    % Suavizado leve + ecualización adaptativa
    G = imgaussfilt(G, 0.8);
    G = adapthisteq(G);

    % Binarización (Otsu) sobre fondo claro con tinta oscura
    T = graythresh(G);
    BW = imbinarize(G, T);

    % Invertir si la tinta quedó en blanco
    if mean(G(BW)) > mean(G(~BW))
        BW = ~BW;
    end

    % Limpiar
    BW = imopen(BW, strel('disk', 1));
    BW = imclose(BW, strel('disk', 2));
    BW = imfill(BW, 'holes');

    % Componente más grande
    CC = bwconncomp(BW);
    if CC.NumObjects==0
        mask = false(size(BW));
        return;
    end
    numPix = cellfun(@numel, CC.PixelIdxList);
    [~, idx] = max(numPix);
    mask = false(size(BW));
    mask(CC.PixelIdxList{idx}) = true;

    % Deskew por orientación del componente
    props = regionprops(mask, 'Orientation');
    if ~isempty(props)
        ang = -props(1).Orientation; % rotar contrario a la orientación
        mask = imrotate(mask, ang, 'bilinear', 'crop');
        mask = bwareafilt(mask, 1);
        mask = imfill(mask, 'holes');
    end
end

function roi = normalizar_roi(mask, outSize)
    % Recorta al bounding box, redimensiona manteniendo aspecto y
    % centra en un lienzo outSize con padding.

    if ~any(mask(:))
        roi = false(outSize);
        return;
    end

    props = regionprops(mask, 'BoundingBox');
    bb = round(props.BoundingBox);
    bb(bb<1) = 1;
    r2 = min(size(mask,1), bb(2)+bb(4)-1);
    c2 = min(size(mask,2), bb(1)+bb(3)-1);
    rec = mask(bb(2):r2, bb(1):c2);

    % Redimensionar manteniendo aspecto
    targetH = outSize(1); targetW = outSize(2);
    [h, w] = size(rec);
    scale = min(targetH/h, targetW/w);
    rec_rs = imresize(rec, scale, 'nearest');

    % Centrar con padding
    roi = false(outSize);
    [hr, wr] = size(rec_rs);
    r0 = floor((targetH-hr)/2) + 1;
    c0 = floor((targetW-wr)/2) + 1;
    roi(r0:r0+hr-1, c0:c0+wr-1) = rec_rs;

    % Cierre suave para bordes quebrados
    roi = imclose(roi, strel('square', 2));
end

function [labels, refs] = cargar_referencias(dir_referencias, outSize)
    % Lee todas las imágenes de la carpeta y devuelve pares (label, máscara)
    exts = {'*.png','*.jpg','*.jpeg','*.bmp','*.tif','*.tiff'};
    files = [];
    for i = 1:numel(exts)
        files = [files; dir(fullfile(dir_referencias, exts{i}))]; %#ok<AGROW>
    end
    if isempty(files)
        error('No se encontraron imágenes en: %s', dir_referencias);
    end

    labels = strings(numel(files),1);
    refs   = cell(numel(files),1);

    for i = 1:numel(files)
        fn = fullfile(dir_referencias, files(i).name);
        Ii = imread(fn);

        % Etiqueta tentativa desde el nombre (primera letra A..Z)
        m = regexp(lower(files(i).name), '([a-z])', 'tokens', 'once');
        if ~isempty(m)
            labels(i) = upper(string(m{1}));
        else
            labels(i) = "¿?";
        end

        mask = extraer_mascara_letra(Ii);
        refs{i} = normalizar_roi(mask, outSize);
    end
end
