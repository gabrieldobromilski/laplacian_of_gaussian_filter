#include <iostream>
#include <vector>
#include <cmath>
#include <opencv2/opencv.hpp>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/*
 *Klasa przechowująca zmienną obrazowa pliku wejsciowego
 */
class input_image {
private:
    int height = 0;
    int width = 0;

public:
    std::vector<std::vector<double>> pixels;
    std::vector<std::vector<int>> filtered_pixels;

    /*
     * Wczytuje plik obrazu i konwertuje go na skale szarosci.
     *
     * Args:
     *    filename: Sciezka do pliku obrazu.
     *
     * Returns:
     *    Aktualizuje macierz 'pixels' wartosciami w skali szarosci.
     */
    void read_image(const std::string& filename) {
        cv::Mat image = cv::imread(filename); // Wczytaj obraz (kolorowy)
        if (image.empty()) {
            std::cerr << "Nie mozna otworzyc pliku: " << filename << std::endl;
            exit(1);
        }

        height = image.rows;
        width = image.cols;

        // Konwersja obrazu kolorowego na skale szarosci
        cv::Mat gray_image;
        cv::cvtColor(image, gray_image, cv::COLOR_BGR2GRAY);

        // Konwersja macierzy OpenCV do 2D wektora
        pixels.resize(height, std::vector<double>(width));
        for (int i = 0; i < height; i++) {
            for (int j = 0; j < width; j++) {
                pixels[i][j] = gray_image.at<uchar>(i, j);
            }
        }
    }

    /*
     * Generuje jadro filtra Gaussa.
     *
     * Args:
     *    kernel_size: Rozmiar jadra (musi byc liczba nieparzysta).
     *    sigma: Odchylenie standardowe funkcji Gaussa.
     *
     * Returns:
     *     wektor 2D reprezentujacy jadro Gaussa.
     */
    std::vector<std::vector<double>> generate_gaussian_kernel(int kernel_size, double sigma) {
        std::vector<std::vector<double>> kernel(kernel_size, std::vector<double>(kernel_size));
        int midpoint = kernel_size / 2;
        double gauss_values_sum = 0.0;

        for (int i = 0; i < kernel_size; i++) {
            for (int j = 0; j < kernel_size; j++) {
                int x = i - midpoint;
                int y = j - midpoint;
                kernel[i][j] = exp(-(x * x + y * y) / (2 * sigma * sigma)) / (2 * M_PI * sigma * sigma);
                gauss_values_sum += kernel[i][j];
            }
        }

        // Normalizacja jadra
        for (int i = 0; i < kernel_size; i++) {
            for (int j = 0; j < kernel_size; j++) {
                kernel[i][j] /= gauss_values_sum;
            }
        }

        return kernel;
    }

    /*
     * Naklada operacje konwolucji na obraz z nalozonym jadrem Gaussowskim.
     *
     * Args:
     *    kernel: wektor 2D reprezentujacy jadro konwolucji.
     *
     * Returns:
     *    2D wektor z wynikowymi wartosciami pikseli po konwolucji.
     */
    std::vector<std::vector<double>> apply_convolution(const std::vector<std::vector<double>>& kernel) {
        int midpoint2 = kernel.size() / 2;
        std::vector<std::vector<double>> result(height, std::vector<double>(width, 0));

        for (int i = midpoint2; i < height - midpoint2; i++) {
            for (int j = midpoint2; j < width - midpoint2; j++) {
                double newValue = 0.0;
                for (int ki = -midpoint2; ki <= midpoint2; ki++) {
                    for (int kj = -midpoint2; kj <= midpoint2; kj++) {
                        newValue += pixels[i + ki][j + kj] * kernel[ki + midpoint2][kj + midpoint2];
                    }
                }
                result[i][j] = newValue;
            }
        }
        return result;
    }

    /*
     * Naklada filtr Laplacjana w celu uwydatnienia krawedzi obrazu.
     *
     * Args:
     *    input: 2D wektor z wartosciami pikseli wejscia.
     *
     * Returns:
     *    2D wektor z wartosciami pikseli po zastosowaniu filtra Laplacjana.
     */
    std::vector<std::vector<double>> apply_laplacian(const std::vector<std::vector<double>>& input) {
        std::vector<std::vector<double>> result(height, std::vector<double>(width, 0));
        const int laplacian_kernel[3][3] = {
            { -1, -1, -1 },
            { -1, 8, -1 },
            { -1, -1, -1 }
        };

        for (int i = 1; i < height - 1; i++) {
            for (int j = 1; j < width - 1; j++) {
                double new_value = 0.0;
                for (int ki = -1; ki <= 1; ki++) {
                    for (int kj = -1; kj <= 1; kj++) {
                        new_value += input[i + ki][j + kj] * laplacian_kernel[ki + 1][kj + 1];
                    }
                }
                result[i][j] = new_value;
            }
        }
        return result;
    }

    /*
     * Normalizuje wartosci pikseli obrazu do zakresu [0, 255].
     *
     * Args:
     *    image_data: 2D wektor z surowymi wartosciami pikseli.
     *
     * Returns:
     *    2D wektor z normalizowanymi wartosciami pikseli.
     */
    std::vector<std::vector<int>> normalize_image(const std::vector<std::vector<double>>& image_data) {
        double min_val = image_data[0][0], max_val = image_data[0][0];
        for (const auto& row : image_data) {
            for (double val : row) {
                min_val = std::min(min_val, val);
                max_val = std::max(max_val, val);
            }
        }

        std::vector<std::vector<int>> normalized(height, std::vector<int>(width));
        for (int i = 0; i < height; i++) {
            for (int j = 0; j < width; j++) {
                normalized[i][j] = static_cast<int>(255 * (image_data[i][j] - min_val) / (max_val - min_val));
            }
        }
        return normalized;
    }

    /*
     * Naklada filtr Laplacian of Gaussian (LoG) na obraz.
     *
     * Args:
     *    size: Rozmiar jadra Gaussa (musi byc liczba nieparzysta).
     *    sigma: Odchylenie standardowe dla jadra Gaussa.
     *
     * Returns:
     *    Aktualizuje macierz 'filtered_pixels' wynikiem LoG.
     */
    void apply_loG(int size, double sigma) {
        auto gaussian_kernel = generate_gaussian_kernel(size, sigma);
        auto blurred = apply_convolution(gaussian_kernel);
        auto laplacian = apply_laplacian(blurred);
        filtered_pixels = normalize_image(laplacian);
    }

    /*
     * Wyswietla oryginalny obraz w skali szarosci przy uzyciu OpenCV.
     *
     */
    void display_original_image() {
        cv::Mat display_image(height, width, CV_8UC1);
        for (int i = 0; i < height; i++) {
            for (int j = 0; j < width; j++) {
                display_image.at<uchar>(i, j) = static_cast<int>(pixels[i][j]);
            }
        }
        cv::imshow("Original Grayscale Image", display_image);
    }

    /*
     * Wyswietla przefiltrowany obraz przy uzyciu OpenCV.
     *
     */
    void display_filtered_image() {
        cv::Mat display_image(height, width, CV_8UC1);
        for (int i = 0; i < height; i++) {
            for (int j = 0; j < width; j++) {
                display_image.at<uchar>(i, j) = filtered_pixels[i][j];
            }
        }
        cv::imshow("Filtered Image", display_image);
    }

    /*
     * Zapisuje przefiltrowany obraz do pliku.
     *
     * Args:
     *    filename: Sciezka do pliku wyjsciowego.
     *
     */
    void write_image(const std::string& filename) {
        cv::Mat output_image(height, width, CV_8UC1);
        for (int i = 0; i < height; i++) {
            for (int j = 0; j < width; j++) {
                output_image.at<uchar>(i, j) = filtered_pixels[i][j];
            }
        }
        cv::imwrite(filename, output_image);
        std::cout << "Filtered image saved to " << filename << "." << std::endl;
    }
};

int main() {
    input_image image;
    image.read_image("D://.Download//Tiger.jpg"); // Sciezka do pliku wejsciowego

    //Inicjalizacja zmiennych przechowujących rozmiar jądra Gaussowskiego oraz wartość sigma
    int kernel_size = 0;
    double sigma = 0.0;

    std::cout << "Podaj rozmiar jadra (liczba nieparzysta): ";
    std::cin >> kernel_size;
    if (kernel_size % 2 == 0) {
        std::cerr << "Rozmiar jadra musi byc liczba nieparzysta!" << std::endl;
        return 1;
    }

    std::cout << "Podaj wartosc sigma: ";
    std::cin >> sigma;
    // Zastosowanie filtra LoG
    image.apply_loG(kernel_size, sigma);

    // Wyswietlenie obrazow
    image.display_original_image(); // Oryginalny obraz
    image.display_filtered_image(); // Obraz przefiltrowany

    // Zapisanie przefiltrowanego obrazu
    image.write_image("output_image.png");

    cv::waitKey(0); // Czekaj na wcisniecie klawisza
    return 0;
}
