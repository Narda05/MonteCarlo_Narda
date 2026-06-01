#include <iostream>
#include <limits>
#include <omp.h>
#include <chrono>

/**
* f(x) = 4.0/(1 + x^2)
* numerical integration of f(x) over range of 0 to 1 which should be equal to PI
**/
long num_steps{ 10000000 };
const double M_PI{ 3.14159265358979323846 };

void PIIntegral()
{
		auto startTime{ std::chrono::steady_clock::now() };
		double step{ 1.0 / (double)num_steps };
		double sum{ 0.0 };
		int num_threads{ omp_get_max_threads() };
		int num_runs{ 10 };
		for (int k{ 0 }; k < num_runs; ++k) {  // repeating the computation num_runs times
#pragma omp parallel for reduction(+: sum)		
			for (int i{ 0 }; i < num_steps; ++i)
			{
				double x = (i + 0.5) * step;
				sum += 4.0 / (1.0 + x * x);
			}
		}

		double pi{ sum * step / num_runs};

		auto endTime{ std::chrono::steady_clock::now() };
		std::cout.precision(15);
		std::cout << "---------------PI INTEGRAL----------------" << std::endl;
		std::cout << "PI for num_steps = " << num_steps << "num_threads=" << num_threads << " is " << pi << " vs exact PI=" << M_PI << std::endl;
		std::cout << "Elapsed time in milliseconds: " << std::chrono::duration_cast<std::chrono::milliseconds>
			(endTime - startTime).count() / num_runs << std::endl;
		std::cout << "\n" << std::endl;
}

void PIMontecarlo()
{
	auto starTime{ std::chrono::steady_clock::now() };

	//Total samples 
	long long totalsamples{ 1000000000 };
	long long inside{ 0 };
	int numThreads{ omp_get_max_threads() };

#pragma omp parallel reduction(+:inside)
	{
		int thread_id{ omp_get_thread_num() };
		unsigned int seed = 42 + thread_id * 1000;
	
#pragma omp for
		for (long long i{ 0 }; i < totalsamples; ++i)
		{
			//Random coordinates between 0 and 1 
			double x = (double)rand() / RAND_MAX;
			double y = (double)rand() / RAND_MAX;

			// Formula x^2 + y^2 <= 1 
			if (x * x + y * y <= 1.0)
			{
				++inside;
			}
		}
	}
	// MonteCarlo formula 4.0 * inside / totalsamples 
	double pi{ 4.0 * (double)inside / (double)totalsamples };

	auto endTime{ std::chrono::steady_clock::now() };

	// 15 decimals 
	std::cout.precision(15);
	std::cout << "---------------PI MONTECARLO----------------" << std::endl;
	std::cout << "PI for totalsamples = " << totalsamples << "num_threads= " << numThreads << " is " << pi << " vs exact PI=" << M_PI << std::endl;
	std::cout << "Elapsed time in milliseconds: " << std::chrono::duration_cast<std::chrono::milliseconds>
		(endTime - starTime).count() << std::endl;
}


int main()
{
	PIIntegral();
	PIMontecarlo();
}