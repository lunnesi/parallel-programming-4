#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <locale.h>
#include <math.h>

int main(int argc, char *argv[]) {
    setlocale(LC_ALL, "RU");
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    long long n = 1000000; //длина векторов
    long long local_n = n / size; 
    if (rank == size - 1) local_n += n % size; //последний процесс берёт остаток

    //выделяем память и инициализируем векторы единицами
    double *local_X = (double*)malloc(local_n * sizeof(double));
    double *local_Y = (double*)malloc(local_n * sizeof(double));
    for (long long i = 0; i < local_n; i++) {
        local_X[i] = 1.0;
        local_Y[i] = 1.0;
    }

    //вычисляем локальное скалярное произведение
    double local_sum = 0.0;
    for (long long i = 0; i < local_n; i++) {
        local_sum += local_X[i] * local_Y[i];
    }

    double global_sum = local_sum;
    int step = 1;

    //алгоритм сдваивания (ас) с выводом шагов
    while (step < size) {
        if (rank % (2*step) == 0) {
            int partner = rank + step;
            if (partner < size) {
                double recv_sum;
                MPI_Recv(&recv_sum, 1, MPI_DOUBLE, partner, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                printf("Process %d: step %d, received %f from process %d\n", rank, step, recv_sum, partner);
                global_sum += recv_sum;
                printf("Process %d: step %d, new sum = %f\n", rank, step, global_sum);
            }
        } else {
            int partner = rank - step;
            printf("Process %d: step %d, sending %f to process %d\n", rank, step, global_sum, partner);
            MPI_Send(&global_sum, 1, MPI_DOUBLE, partner, 0, MPI_COMM_WORLD);
            break; //процесс завершает участие после отправки
        }
        step *= 2;
    }

    //вывод глобального результата
    if (rank == 0) {
        printf("Scalar product of vectors = %f\n", global_sum);
    }

    free(local_X);
    free(local_Y);

    MPI_Finalize();
    return 0;
}
