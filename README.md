# Компьютерная графика

Вариант 11 — правильный икосаэдр. Чистая первая работа — ветка `lab1`, камера и свет — `lab2`, текстуры — `lab3`. Эта ветка `lab4` добавляет тень от направленного света. Запускать исполняемый файл нужно из корня репозитория: рядом должны лежать `shaders` и `textures`.

## Лабораторная работа 1. Основы 3D-графики

Правильный икосаэдр собран из двенадцати вершин: это циклические перестановки `(0, ±1, ±φ)`, где `φ` — золотое сечение, после нормировки на единичную сферу. Двадцать граней имеют рёбра одной длины, цвет вершины берётся из её локальной позиции. Из ImGui переключаются перспективная и ортографическая проекции, задаются позиция, поворот, масштаб и движение по лемнискате Жероно с паузой и скоростью. Два тела рисуются одним конвейером и общим мешем.

## Лабораторная работа 2. Камера и освещение

Камера задаётся положением, рысканием, тангажом и углом обзора. У вершин икосаэдра нормаль совпадает с нормированной позицией. Свет считается по Блинну–Фонгу: рассеянный цвет, направленное солнце и массивы точечных и прожекторных источников в storage-буферах. Точечные и прожекторные источники затухают по закону обратных квадратов, у прожектора мягкий край между внутренним и внешним углом, а в панели источники можно добавлять и удалять. Набор дескрипторов сцены хранит view-projection и источники, набор модели — матрицу, альбедо, цвет и степень блика.

## Лабораторная работа 3. Текстурирование

Альбедо читается из BMP на диске: шахматка, полосы и кольца копируются в `VkImage` через staging-буфер и накладываются по сферическим текстурным координатам. Вершины и индексы лежат в памяти GPU. У каждой текстуры свой набор дескрипторов, а свойства обеих моделей лежат в одном динамическом uniform-буфере: сдвиг выбирается при привязке набора. У второго икосаэдра то же изображение читается дважды по сдвинутым координатам, цвет модулируется волной от времени, и этот режим включается push-константой, а не полем материала.

## Лабораторная работа 4. Карта теней

Каждый кадр солнце рисует карту глубины отдельным вершинным конвейером через динамический рендеринг Vulkan 1.3, без render pass. Проекция солнца ортографическая, камера смотрит вдоль направления света, а в панели задаются размер области и смещение глубины. Карта сравнивается семплером `sampler2DShadow`, и этот коэффициент умножает только прямой свет солнца: рассеянный свет, точки и прожекторы остаются без тени. Под икосаэдрами лежит пол, чтобы тень было видно.

## Сборка

Нужны CMake, компилятор C++20 и Vulkan SDK (`glslc` в `PATH`).

```bash
cmake --preset msvc-debug
cmake --build build-debug --config Debug --parallel
```

На Windows без MSVC подойдёт MinGW:

```bash
cmake -G Ninja -B build-debug -DCMAKE_BUILD_TYPE=Debug -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++
cmake --build build-debug --parallel
```

# 🌋 Vulkan Starter App

## Getting started

You need C++ compiler, Vulkan SDK and CMake installed before you can build this project.

This project uses C++20 standard and thus requires either of those compilers:
- GCC 10.X
- Clang 10
- Microsoft Visual Studio 2019

This is officially tested on *Windows* and *GNU/Linux platforms*, no *macOS* support yet.
If you have a working macOS solution of this code, consider submitting a PR so others
can build this example code without a hassle!

<ins>**1. Downloading the repository**</ins>

Start by cloning the repository with `git clone --depth 1 https://github.com/vladeemerr/vulkan-starter-app`

This repository does not contain any submodules, it utilizes CMake's `FetchContent` feature instead.

<ins>**2. Configuring the project**</ins>

Run either one of the CMake lines to download dependencies and configure the project:

```bash
cmake --preset debug      # for GNU/Linux (GCC/Clang)
cmake --preset msvc-debug # for Windows (Visual Studio 2019)
```

If you wish to build in `release` mode, change `debug` to `release`.

If changes are made (added/removed files), or if you want to regenerate project files, rerun the command above.

<ins>**3. Building**</ins>

To build the project, use the line below. You are most likely using `debug` preset, so
the directory that will eventually contain your build files is named `build-debug`.

Likewise for `release` that directory will be named `build-release`

Run one those commands, depending on which preset you chose:

```bash
cmake --build build-debug --parallel # for debug
cmake --build build-release --parallel # for release
```

### Running

`build-*` directory will contain the executable in one of the subdirectories after successful build.

For `msvc-{debug|release}` builds output subdirectory is set to `Debug` or `Release` respectively.
For other configurations output subdirectory is set to `vulkan-starter-app`.

**Make sure your working directory is set to the project root!**
Project root is where this README file resides. Otherwise, the
code responsible for loading shaders or other resources from files will fail,
because relative paths are used.

### Compiling shaders

`CMakeLists.txt` has a build recipe for compiling shader files
along with an application. Look for a comment in this file to see
how to compile your shaders.
